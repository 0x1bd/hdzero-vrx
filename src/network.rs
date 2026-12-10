use std::path::Path;

use burn::module::{ModuleMapper, Param};
use burn::nn::PaddingConfig2d;
use burn::nn::conv::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig};
use burn::prelude::*;
use burn::store::{ModuleSnapshot, PytorchStore};
use burn::tensor::activation::leaky_relu;
use burn::tensor::module::max_pool2d;
use burn::tensor::ops::MaxPoolOptions;
use burn::tensor::{FloatDType, TensorData};

use crate::hdzero::Layout;
use crate::video::{Frame, ImageProcessor};

const SLOPE: f64 = 0.1;

#[derive(Module, Debug)]
struct Block {
    first: Conv2d,
    second: Conv2d,
}

impl Block {
    fn new(inputs: usize, outputs: usize, device: &Device) -> Self {
        let conv = |inputs, outputs| {
            Conv2dConfig::new([inputs, outputs], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device)
        };
        Self {
            first: conv(inputs, outputs),
            second: conv(outputs, outputs),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = leaky_relu(self.first.forward(x), SLOPE);
        leaky_relu(self.second.forward(x), SLOPE)
    }
}

#[derive(Module, Debug)]
struct Compact {
    encoders: Vec<Block>,
    middle: Block,
    ups: Vec<ConvTranspose2d>,
    decoders: Vec<Block>,
    out: Conv2d,
}

fn unshuffle(x: Tensor<4>) -> Tensor<4> {
    let [n, c, h, w] = x.dims();
    x.reshape([n, c, h / 2, 2, w / 2, 2])
        .permute([0, 1, 3, 5, 2, 4])
        .reshape([n, c * 4, h / 2, w / 2])
}

fn shuffle(x: Tensor<4>) -> Tensor<4> {
    let [n, c, h, w] = x.dims();
    x.reshape([n, c / 4, 2, 2, h, w])
        .permute([0, 1, 4, 2, 5, 3])
        .reshape([n, c / 4, h * 2, w * 2])
}

impl Compact {
    fn new(widths: &[usize], device: &Device) -> Self {
        let (&deepest, outer) = widths.split_last().expect("network widths");
        let mut inputs = 6 * 4 + 4;
        let mut encoders = Vec::new();
        for &width in outer {
            encoders.push(Block::new(inputs, width, device));
            inputs = width;
        }
        let middle = Block::new(inputs, deepest, device);
        inputs = deepest;
        let mut ups = Vec::new();
        let mut decoders = Vec::new();
        for &width in outer.iter().rev() {
            ups.push(
                ConvTranspose2dConfig::new([inputs, width], [2, 2])
                    .with_stride([2, 2])
                    .init(device),
            );
            decoders.push(Block::new(2 * width, width, device));
            inputs = width;
        }
        let out = Conv2dConfig::new([inputs, 12], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init(device);
        Self {
            encoders,
            middle,
            ups,
            decoders,
            out,
        }
    }

    fn forward(&self, received: Tensor<4>, risk: Tensor<4>, previous: Tensor<4>) -> Tensor<4> {
        let mut x = Tensor::cat(
            vec![unshuffle(received.clone()), unshuffle(previous), risk],
            1,
        );
        let mut skips = Vec::new();
        for encoder in &self.encoders {
            x = encoder.forward(x);
            skips.push(x.clone());
            x = max_pool2d(x, MaxPoolOptions::new([2, 2]));
        }
        x = self.middle.forward(x);
        for ((up, decoder), skip) in self
            .ups
            .iter()
            .zip(&self.decoders)
            .zip(skips.into_iter().rev())
        {
            x = decoder.forward(Tensor::cat(vec![up.forward(x), skip], 1));
        }
        (received + shuffle(self.out.forward(x))).clamp(0.0, 1.0)
    }
}

struct Half;

impl ModuleMapper for Half {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|tensor| tensor.cast(FloatDType::F16))
    }
}

pub struct Restorer {
    network: Compact,
    device: Device,
    previous: Option<Tensor<4>>,
}

impl Restorer {
    pub fn load(path: &Path, widths: &[usize], layout: Layout) -> Result<Self, String> {
        if (layout.width, layout.height) != (960, 720) {
            return Err("the network only supports 720p".into());
        }
        let device = Device::default();
        let mut network = Compact::new(widths, &device);
        let mut store = PytorchStore::from_file(path)
            .map_indices_contiguous(false)
            .with_key_remapping(r"^(encoders\.\d+|decoders\.\d+|middle)\.0\.", "$1.first.")
            .with_key_remapping(r"^(encoders\.\d+|decoders\.\d+|middle)\.2\.", "$1.second.");
        network
            .load_from(&mut store)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let network = network.map(&mut Half);
        let (width, height) = (layout.width, layout.height);
        let blank = Tensor::<4>::zeros([1, 3, height, width], &device).cast(FloatDType::F16);
        let risk = Tensor::<4>::zeros([1, 4, height / 2, width / 2], &device).cast(FloatDType::F16);
        let _ = network
            .forward(blank.clone(), risk, blank)
            .cast(FloatDType::F32)
            .into_data();
        Ok(Self {
            network,
            device,
            previous: None,
        })
    }

    fn risk(&self, risk: &[f32], rows: usize, columns: usize) -> Tensor<4> {
        let risk = Tensor::<4>::from_data(
            TensorData::new(risk.to_vec(), [1, rows, columns, 4]),
            &self.device,
        )
        .permute([0, 3, 1, 2]);
        let error = risk
            .clone()
            .slice([0..1, 0..3, 0..rows, 0..columns])
            .log1p()
            / 10.0;
        let header = risk.slice([0..1, 3..4, 0..rows, 0..columns]);
        Tensor::cat(vec![error, header], 1)
            .reshape([1, 4, rows, 1, columns, 1])
            .repeat_dim(3, 4)
            .repeat_dim(5, 4)
            .reshape([1, 4, rows * 4, columns * 4])
            .cast(FloatDType::F16)
    }
}

impl ImageProcessor for Restorer {
    fn process(&mut self, frame: &mut Frame<'_>) {
        if frame.risk.is_empty() {
            return;
        }
        let (width, height) = (frame.layout.width, frame.layout.height);
        let bytes = 4 * width * height;
        let plane = width * height;
        let mut planes = vec![0.0f32; 3 * plane];
        for (index, pixel) in frame.pixels[..bytes].chunks_exact(4).enumerate() {
            for channel in 0..3 {
                planes[channel * plane + index] = f32::from(pixel[channel]) / 255.0;
            }
        }
        let received =
            Tensor::<4>::from_data(TensorData::new(planes, [1, 3, height, width]), &self.device)
                .cast(FloatDType::F16);
        let risk = self.risk(frame.risk, height / 8, width / 8);
        let previous = match self.previous.take() {
            Some(previous) if !frame.fresh => previous,
            _ => received.clone(),
        };
        let output = self.network.forward(received, risk, previous);
        self.previous = Some(output.clone());
        let output = output
            .permute([0, 2, 3, 1])
            .cast(FloatDType::F32)
            .into_data();
        let values = output.as_slice::<f32>().expect("f32 output");
        for (pixel, value) in frame.pixels[..bytes]
            .chunks_exact_mut(4)
            .zip(values.chunks_exact(3))
        {
            for (byte, value) in pixel.iter_mut().zip(value) {
                *byte = (value * 255.0 + 0.5) as u8;
            }
        }
    }
}
