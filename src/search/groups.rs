//! Independent still-image jobs share an immutable source and scorer. Keep
//! each palette's variants together so smoothing can reuse undithered indices.
use super::{palette, par, BoxError, Scorer, Search, Variant, DEFAULT_VARIANTS, HIGH, REFERENCE};
use crate::codec::palette_size_hint;
use std::sync::Arc;

type Key = (u32, Variant);

impl Search<'_> {
    pub(super) fn ensure_prepared(&mut self) {
        if self.prepared.is_some() || !self.opaque || self.timing.is_some() || self.pixels.len() > palette::Prepared::MAX_PIXELS {
            return;
        }
        let start = self.tick();
        self.prepared = Some(Arc::new(palette::Prepared::new(self.pixels, self.w, self.h, self.use_wu)));
        self.profile.quantize += self.tick() - start;
    }

    /// The scorer only reads the source. The other job owns the mutable
    /// search until both finish, so nested Rayon jobs never wait on a lock.
    pub(super) fn prepare_with_reference(&mut self, prepare: impl FnOnce(&mut Self) -> Result<(), BoxError> + Send) -> Result<(), BoxError> {
        let (pixels, w, h, clock) = (self.pixels, self.w, self.h, self.clock);
        let tick = || clock.map_or(0., |f| f());
        let ((reference, elapsed), prepared) = par::join(
            || {
                let start = tick();
                let reference = Scorer::new(pixels, w, h).map_err(|e| e.to_string());
                (reference, tick() - start)
            },
            || prepare(self).map_err(|e| e.to_string()),
        );
        prepared?;
        self.reference = Some(reference?);
        self.profile.reference += elapsed;
        Ok(())
    }

    pub(super) fn initial_candidates(&mut self, variants: &[Variant]) -> Result<(), BoxError> {
        if self.reference.is_none() {
            self.prepare_with_reference(|s| {
                s.ensure_prepared();
                Ok(())
            })?;
        }
        let keys: Vec<_> = std::iter::once(REFERENCE).chain(variants.iter().copied()).map(|v| (HIGH, v)).collect();
        self.grouped(&keys, true)
    }

    /// Remap in variant order for smoothing, then compare independent images.
    fn score_group(&mut self, group: &[Key]) -> Result<(), BoxError> {
        for &key in group {
            self.candidate(key)?;
        }
        let reference = self.reference.as_ref().expect("initial reference");
        let start = self.tick();
        let scores = par::map(group, |key| {
            let e = &self.evaluations[key];
            reference.compare_palette(&e.palette, &e.indices).map_err(|e| e.to_string())
        });
        self.profile.score += self.tick() - start;
        for (key, score) in group.iter().zip(scores) {
            self.evaluations.get_mut(key).unwrap().score = Some(score?);
        }
        Ok(())
    }

    fn grouped(&mut self, keys: &[Key], score: bool) -> Result<(), BoxError> {
        let mut groups: Vec<Vec<Key>> = Vec::new();
        for &(count, variant) in keys {
            let key = (count, variant);
            if self.evaluations.contains_key(&key) {
                continue;
            }
            if let Some(cached) = self.previous.remove(&key) {
                self.evaluations.insert(key, cached);
                continue;
            }
            if let Some(group) = groups.iter_mut().find(|g| g[0].0 == count && g[0].1.source == variant.source) {
                group.push(key);
            } else {
                groups.push(vec![key]);
            }
        }
        if groups.len() < 2 {
            for &(count, variant) in keys {
                if score {
                    self.evaluate(count, variant)?;
                } else {
                    self.candidate((count, variant))?;
                }
            }
            return Ok(());
        }
        self.ensure_prepared();
        let parts = par::map(&groups, |group| -> Result<_, String> {
            let mut part = Search::empty(self.pixels, self.w, self.h, None, self.clock, self.use_wu);
            part.reference = self.reference.clone();
            part.prepared = self.prepared.clone();
            let palette_key = (group[0].0, group[0].1.source);
            if let Some(palette) = self.palettes.get(&palette_key) {
                part.palettes.insert(palette_key, palette.clone());
            }
            if score {
                part.score_group(group).map_err(|e| e.to_string())?;
            } else {
                for &key in group {
                    part.candidate(key).map_err(|e| e.to_string())?;
                }
            }
            Ok(part)
        });
        for part in parts {
            let part = part?;
            self.palettes.extend(part.palettes);
            self.evaluations.extend(part.evaluations);
            self.profile = self.profile.plus(part.profile);
        }
        Ok(())
    }

    pub(super) fn sorted_roughly(&mut self, mut keys: Vec<Key>) -> Result<Vec<Key>, BoxError> {
        let parallel = cfg!(feature = "parallel")
            && self.timing.is_none()
            && self.pixels.len() <= par::WORKING_PIXELS
            && keys.len() > 1
            && keys.len() <= DEFAULT_VARIANTS.len()
            && keys.iter().all(|key| DEFAULT_VARIANTS.contains(&key.1));
        if parallel {
            self.grouped(&keys, false)?;
        } else {
            for &key in &keys {
                self.candidate(key)?;
            }
        }
        let start = self.tick();
        if self.timing.is_some() {
            keys.sort_by_cached_key(|&key| self.encoded(key).len());
        } else {
            let size = |key: &Key| {
                let e = &self.evaluations[key];
                palette_size_hint(&e.palette, &e.indices, self.w)
            };
            if parallel {
                let sizes = par::map(&keys, size);
                let mut ranked: Vec<_> = keys.into_iter().zip(sizes).collect();
                // Stable ties follow variant order, independent of completion order.
                ranked.sort_by_key(|item| item.1);
                keys = ranked.into_iter().map(|(key, _)| key).collect();
            } else {
                keys.sort_by_cached_key(size);
            }
        }
        self.profile.encode += self.tick() - start;
        Ok(keys)
    }
}
