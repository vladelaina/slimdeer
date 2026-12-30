//! Independent still-image jobs share an immutable source and scorer. Keep
//! each palette's variants together so smoothing can reuse undithered indices.
use super::{palette, par, BoxError, Search, Variant, DEFAULT_VARIANTS, HIGH, REFERENCE};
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

    /// A preview does not always need its plain palette. Request only the
    /// mandatory scores so the search and reported evaluation count stay intact.
    pub(super) fn initial_candidates(&mut self, variants: &[Variant], include_reference: bool) -> Result<(), BoxError> {
        self.ensure_reference()?;
        let keys: Vec<_> = include_reference.then_some(REFERENCE).into_iter().chain(variants.iter().copied()).map(|v| (HIGH, v)).collect();
        self.grouped(&keys, true)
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
            for &(count, variant) in group {
                if score {
                    part.evaluate(count, variant).map_err(|e| e.to_string())?;
                } else {
                    part.candidate((count, variant)).map_err(|e| e.to_string())?;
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
