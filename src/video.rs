use std::time::Instant;

use crate::hdzero::Layout;

pub struct Frame<'a> {
    pub pixels: &'a mut [u8],
    pub layout: Layout,
    #[cfg_attr(not(feature = "network"), allow(dead_code))]
    pub risk: &'a [f32],
    #[cfg_attr(not(feature = "network"), allow(dead_code))]
    pub fresh: bool,
    pub first_input: Instant,
    pub last_input: Instant,
}

pub trait ImageProcessor {
    fn process(&mut self, frame: &mut Frame<'_>);
}

impl<P: ImageProcessor + ?Sized> ImageProcessor for Box<P> {
    fn process(&mut self, frame: &mut Frame<'_>) {
        (**self).process(frame);
    }
}

pub struct Passthrough;

impl ImageProcessor for Passthrough {
    fn process(&mut self, _: &mut Frame<'_>) {}
}
