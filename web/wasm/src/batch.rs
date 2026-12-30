//! Copy JavaScript buffers on the calling worker. The shared Rayon pool
//! handles only Rust data. Return one independent result per input.
use slimdeer::batch;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct BatchItem {
    file: Vec<u8>,
    report: String,
    error: Option<String>,
    ms: f64,
}

#[wasm_bindgen]
impl BatchItem {
    #[wasm_bindgen(getter)]
    pub fn file(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.file)
    }
    #[wasm_bindgen(getter)]
    pub fn report(&self) -> String {
        self.report.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn error(&self) -> Option<String> {
        self.error.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn ms(&self) -> f64 {
        self.ms
    }
}

/// Compress a bounded group with the website's default target and preview.
/// Ineligible groups go through the worker's normal single-file checks.
#[wasm_bindgen]
pub fn compress_batch(inputs: Vec<js_sys::Uint8Array>, webp: bool) -> Result<Vec<BatchItem>, JsError> {
    if inputs.len() > batch::MAX_FILES || inputs.iter().any(|a| a.length() as usize > batch::MAX_BYTES) {
        return Err(JsError::new("batch too large"));
    }
    let buffers: Vec<_> = inputs.iter().map(|a| a.to_vec()).collect();
    if !buffers.iter().all(|bytes| batch::eligible(bytes)) {
        return Err(JsError::new("expected small still PNGs or JPEGs"));
    }
    let settings = super::settings(None, None);
    Ok(batch::map(&buffers, |bytes| {
        let start = js_sys::Date::now();
        let result = if webp {
            slimdeer::compress_webp(bytes, &settings).map(|out| (out.json(), out.webp))
        } else if slimdeer::jpeg::is_jpeg(bytes) {
            slimdeer::compress_jpeg(bytes, &settings).map(|out| (out.json(), out.jpeg))
        } else {
            slimdeer::compress(bytes, &settings).map(|out| (out.json(), out.png))
        };
        let ms = js_sys::Date::now() - start;
        match result {
            Ok((report, file)) => BatchItem { file, report, ms, error: None },
            Err(e) => BatchItem { file: Vec::new(), report: String::new(), ms, error: Some(e.to_string()) },
        }
    }))
}
