// Generated from Kokoro v1.0 ONNX by burn-onnx (see scripts/convert-kokoro-onnx.sh).
// Do not edit by hand — regenerate when the ONNX or burn-onnx pin changes.
extern crate alloc;
use burn::prelude::*;
use burn::nn::BiLstm;
use burn::nn::BiLstmConfig;
use burn::nn::LayerNorm;
use burn::nn::LayerNormConfig;
use burn::nn::Linear;
use burn::nn::LinearConfig;
use burn::nn::LstmState;
use burn::nn::PaddingConfig1d;
use burn::nn::conv::Conv1d;
use burn::nn::conv::Conv1dConfig;
use burn::nn::conv::ConvTranspose1d;
use burn::nn::conv::ConvTranspose1dConfig;
use burn::tensor::Bytes;
use burn::tensor::DType;
use burn_store::BurnpackStore;
use burn_store::ModuleSnapshot;

/// Runtime allocation device, moved alongside the model's parameters.
#[derive(Clone, Debug)]
struct AllocationDevice(Device);
impl burn::module::Module for AllocationDevice {
    fn collect_devices(
        &self,
        mut devices: burn::module::Devices,
    ) -> burn::module::Devices {
        if !devices.contains(&self.0) {
            devices.push(self.0.clone());
        }
        devices
    }
    fn to_device(self, device: &Device) -> Self {
        Self(device.clone().with_autodiff_context_from(&self.0))
    }
    fn fork(self, device: &Device) -> Self {
        self.to_device(device)
    }
    fn visit<V: burn::module::ModuleVisitor>(&self, _visitor: &mut V) {}
    fn map<M: burn::module::ModuleMapper>(self, _mapper: &mut M) -> Self {
        self
    }
    fn materialize(self) -> Self {
        self
    }
    fn valid(&self) -> Self {
        Self(self.0.clone().without_autodiff())
    }
    fn train(self) -> Self {
        #[allow(dead_code)]
        trait AutodiffFallback {
            fn autodiff(self) -> Self;
        }
        impl AutodiffFallback for Device {
            fn autodiff(self) -> Self {
                self
            }
        }
        Self(self.0.autodiff())
    }
}
impl burn::module::ModuleDisplayDefault for AllocationDevice {
    fn content(&self, content: burn::module::Content) -> Option<burn::module::Content> {
        content.add_debug_attribute("device", &self.0).optional()
    }
}
impl burn::module::ModuleDisplay for AllocationDevice {}

#[derive(Module, Debug)]
pub struct Submodule1 {
    constant1: burn::module::Param<Tensor<2>>,
    constant2: burn::module::Param<Tensor<2>>,
    linear1: Linear,
    linear2: Linear,
    linear3: Linear,
    linear4: Linear,
    linear5: Linear,
    linear6: Linear,
    linear7: Linear,
    linear8: Linear,
    linear9: Linear,
    linear10: Linear,
    linear11: Linear,
    linear12: Linear,
    linear13: Linear,
    linear14: Linear,
    linear15: Linear,
    linear16: Linear,
    linear17: Linear,
    linear18: Linear,
    linear19: Linear,
    linear20: Linear,
    linear21: Linear,
    linear22: Linear,
    linear23: Linear,
    linear24: Linear,
    linear25: Linear,
    linear26: Linear,
    linear27: Linear,
    linear28: Linear,
    linear29: Linear,
    linear30: Linear,
    linear31: Linear,
    linear32: Linear,
    linear33: Linear,
    linear34: Linear,
    linear35: Linear,
    linear36: Linear,
    linear37: Linear,
    linear38: Linear,
    linear39: Linear,
    linear40: Linear,
    linear41: Linear,
    linear42: Linear,
    linear43: Linear,
    linear44: Linear,
    linear45: Linear,
    linear46: Linear,
    linear47: Linear,
    linear48: Linear,
    linear49: Linear,
    linear50: Linear,
    linear51: Linear,
    linear52: Linear,
    linear53: Linear,
    linear54: Linear,
    linear55: Linear,
    device: AllocationDevice,
}
impl Submodule1 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let constant1: burn::module::Param<Tensor<2>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
            >::zeros([178, 128], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [178, 128].into(),
        );
        let constant2: burn::module::Param<Tensor<2>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
            >::zeros([178, 512], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [178, 512].into(),
        );
        let linear1 = LinearConfig::new(128, 1024).with_bias(true).init(device);
        let linear2 = LinearConfig::new(128, 1024).with_bias(true).init(device);
        let linear3 = LinearConfig::new(128, 1024).with_bias(true).init(device);
        let linear4 = LinearConfig::new(128, 1024).with_bias(true).init(device);
        let linear5 = LinearConfig::new(128, 1024).with_bias(true).init(device);
        let linear6 = LinearConfig::new(128, 1024).with_bias(true).init(device);
        let linear7 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear8 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear9 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear10 = LinearConfig::new(128, 1024).with_bias(true).init(device);
        let linear11 = LinearConfig::new(128, 1024).with_bias(true).init(device);
        let linear12 = LinearConfig::new(128, 1024).with_bias(true).init(device);
        let linear13 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear14 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear15 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear16 = LinearConfig::new(128, 1028).with_bias(true).init(device);
        let linear17 = LinearConfig::new(128, 2048).with_bias(true).init(device);
        let linear18 = LinearConfig::new(128, 2180).with_bias(true).init(device);
        let linear19 = LinearConfig::new(128, 2048).with_bias(true).init(device);
        let linear20 = LinearConfig::new(128, 2180).with_bias(true).init(device);
        let linear21 = LinearConfig::new(128, 2048).with_bias(true).init(device);
        let linear22 = LinearConfig::new(128, 2180).with_bias(true).init(device);
        let linear23 = LinearConfig::new(128, 2048).with_bias(true).init(device);
        let linear24 = LinearConfig::new(128, 2180).with_bias(true).init(device);
        let linear25 = LinearConfig::new(128, 1024).with_bias(true).init(device);
        let linear26 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear27 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear28 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear29 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear30 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear31 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear32 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear33 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear34 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear35 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear36 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear37 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear38 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear39 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear40 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear41 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear42 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear43 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear44 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear45 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear46 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear47 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear48 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear49 = LinearConfig::new(128, 512).with_bias(true).init(device);
        let linear50 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear51 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear52 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear53 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear54 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear55 = LinearConfig::new(128, 256).with_bias(true).init(device);
        Self {
            constant1,
            constant2,
            linear1,
            linear2,
            linear3,
            linear4,
            linear5,
            linear6,
            linear7,
            linear8,
            linear9,
            linear10,
            linear11,
            linear12,
            linear13,
            linear14,
            linear15,
            linear16,
            linear17,
            linear18,
            linear19,
            linear20,
            linear21,
            linear22,
            linear23,
            linear24,
            linear25,
            linear26,
            linear27,
            linear28,
            linear29,
            linear30,
            linear31,
            linear32,
            linear33,
            linear34,
            linear35,
            linear36,
            linear37,
            linear38,
            linear39,
            linear40,
            linear41,
            linear42,
            linear43,
            linear44,
            linear45,
            linear46,
            linear47,
            linear48,
            linear49,
            linear50,
            linear51,
            linear52,
            linear53,
            linear54,
            linear55,
            device: AllocationDevice(device.clone()),
        }
    }
    #[allow(dead_code)]
    fn device(&self) -> &Device {
        &self.device.0
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    /// # Arguments
    /// - `tokens`: expected dtype `DType::I64`
    /// - `style`: expected dtype `DType::F32`
    pub fn forward(
        &self,
        tokens: Tensor<2, Int>,
        style: Tensor<2>,
    ) -> (
        Tensor<2>,
        i64,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<2>,
        Tensor<3>,
        Tensor<3>,
        Tensor<2>,
    ) {
        let shape1_out1: [i64; 2] = {
            let axes = &tokens.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let constant1_out1 = self.constant1.val();
        let gather1_out1 = {
            let axis_size = constant1_out1.dims()[0] as i64;
            let negative = tokens.clone().clone().lower_elem(0i64);
            let corrected = tokens.clone().clone() + axis_size;
            let indices = tokens.clone().mask_where(negative, corrected);
            constant1_out1.take::<2, 3>(0, indices)
        };
        let constant2_out1 = self.constant2.val();
        let gather2_out1 = {
            let axis_size = constant2_out1.dims()[0] as i64;
            let negative = tokens.clone().lower_elem(0i64);
            let corrected = tokens.clone() + axis_size;
            let indices = tokens.mask_where(negative, corrected);
            constant2_out1.take::<2, 3>(0, indices)
        };
        let slice1_out1 = style.clone().slice(s![.., 128..]);
        let slice2_out1 = style.slice(s![.., 0..128]);
        let gather3_out1 = shape1_out1[1] as i64;
        let transpose1_out1 = gather2_out1.permute([0, 2, 1]);
        let linear1_out1 = self.linear1.forward(slice1_out1.clone());
        let linear2_out1 = self.linear2.forward(slice1_out1.clone());
        let linear3_out1 = self.linear3.forward(slice1_out1.clone());
        let linear4_out1 = self.linear4.forward(slice1_out1.clone());
        let linear5_out1 = self.linear5.forward(slice1_out1.clone());
        let linear6_out1 = self.linear6.forward(slice1_out1.clone());
        let linear7_out1 = self.linear7.forward(slice1_out1.clone());
        let linear8_out1 = self.linear8.forward(slice1_out1.clone());
        let linear9_out1 = self.linear9.forward(slice1_out1.clone());
        let linear10_out1 = self.linear10.forward(slice1_out1.clone());
        let linear11_out1 = self.linear11.forward(slice1_out1.clone());
        let linear12_out1 = self.linear12.forward(slice1_out1.clone());
        let linear13_out1 = self.linear13.forward(slice1_out1.clone());
        let linear14_out1 = self.linear14.forward(slice1_out1.clone());
        let linear15_out1 = self.linear15.forward(slice1_out1.clone());
        let linear16_out1 = self.linear16.forward(slice2_out1.clone());
        let linear17_out1 = self.linear17.forward(slice2_out1.clone());
        let linear18_out1 = self.linear18.forward(slice2_out1.clone());
        let linear19_out1 = self.linear19.forward(slice2_out1.clone());
        let linear20_out1 = self.linear20.forward(slice2_out1.clone());
        let linear21_out1 = self.linear21.forward(slice2_out1.clone());
        let linear22_out1 = self.linear22.forward(slice2_out1.clone());
        let linear23_out1 = self.linear23.forward(slice2_out1.clone());
        let linear24_out1 = self.linear24.forward(slice2_out1.clone());
        let linear25_out1 = self.linear25.forward(slice2_out1.clone());
        let linear26_out1 = self.linear26.forward(slice2_out1.clone());
        let linear27_out1 = self.linear27.forward(slice2_out1.clone());
        let linear28_out1 = self.linear28.forward(slice2_out1.clone());
        let linear29_out1 = self.linear29.forward(slice2_out1.clone());
        let linear30_out1 = self.linear30.forward(slice2_out1.clone());
        let linear31_out1 = self.linear31.forward(slice2_out1.clone());
        let linear32_out1 = self.linear32.forward(slice2_out1.clone());
        let linear33_out1 = self.linear33.forward(slice2_out1.clone());
        let linear34_out1 = self.linear34.forward(slice2_out1.clone());
        let linear35_out1 = self.linear35.forward(slice2_out1.clone());
        let linear36_out1 = self.linear36.forward(slice2_out1.clone());
        let linear37_out1 = self.linear37.forward(slice2_out1.clone());
        let linear38_out1 = self.linear38.forward(slice2_out1.clone());
        let linear39_out1 = self.linear39.forward(slice2_out1.clone());
        let linear40_out1 = self.linear40.forward(slice2_out1.clone());
        let linear41_out1 = self.linear41.forward(slice2_out1.clone());
        let linear42_out1 = self.linear42.forward(slice2_out1.clone());
        let linear43_out1 = self.linear43.forward(slice2_out1.clone());
        let linear44_out1 = self.linear44.forward(slice2_out1.clone());
        let linear45_out1 = self.linear45.forward(slice2_out1.clone());
        let linear46_out1 = self.linear46.forward(slice2_out1.clone());
        let linear47_out1 = self.linear47.forward(slice2_out1.clone());
        let linear48_out1 = self.linear48.forward(slice2_out1.clone());
        let linear49_out1 = self.linear49.forward(slice2_out1.clone());
        let linear50_out1 = self.linear50.forward(slice2_out1.clone());
        let linear51_out1 = self.linear51.forward(slice2_out1.clone());
        let linear52_out1 = self.linear52.forward(slice2_out1.clone());
        let linear53_out1 = self.linear53.forward(slice2_out1.clone());
        let linear54_out1 = self.linear54.forward(slice2_out1.clone());
        let linear55_out1 = self.linear55.forward(slice2_out1.clone());
        (
            slice2_out1,
            gather3_out1,
            linear1_out1,
            linear2_out1,
            linear3_out1,
            linear4_out1,
            linear5_out1,
            linear6_out1,
            linear7_out1,
            linear8_out1,
            linear9_out1,
            linear10_out1,
            linear11_out1,
            linear12_out1,
            linear13_out1,
            linear14_out1,
            linear15_out1,
            linear16_out1,
            linear17_out1,
            linear18_out1,
            linear19_out1,
            linear20_out1,
            linear21_out1,
            linear22_out1,
            linear23_out1,
            linear24_out1,
            linear25_out1,
            linear26_out1,
            linear27_out1,
            linear28_out1,
            linear29_out1,
            linear30_out1,
            linear31_out1,
            linear32_out1,
            linear33_out1,
            linear34_out1,
            linear35_out1,
            linear36_out1,
            linear37_out1,
            linear38_out1,
            linear39_out1,
            linear40_out1,
            linear41_out1,
            linear42_out1,
            linear43_out1,
            linear44_out1,
            linear45_out1,
            linear46_out1,
            linear47_out1,
            linear48_out1,
            linear49_out1,
            linear50_out1,
            linear51_out1,
            linear52_out1,
            linear53_out1,
            linear54_out1,
            linear55_out1,
            transpose1_out1,
            gather1_out1,
            slice1_out1,
        )
    }
}
#[derive(Module, Debug)]
pub struct Submodule2 {
    linear56: Linear,
    linear57: Linear,
    linear58: Linear,
    linear59: Linear,
    linear60: Linear,
    linear61: Linear,
    linear62: Linear,
    linear63: Linear,
    linear64: Linear,
    linear65: Linear,
    linear66: Linear,
    linear67: Linear,
    linear68: Linear,
    linear69: Linear,
    linear70: Linear,
    linear71: Linear,
    linear72: Linear,
    linear73: Linear,
    conv1d1: Conv1d,
    constant158: burn::module::Param<Tensor<2, Int>>,
    constant159: burn::module::Param<Tensor<2, Int>>,
    constant168: burn::module::Param<Tensor<2>>,
    layernormalization1: LayerNorm,
    constant171: burn::module::Param<Tensor<1>>,
    constant172: burn::module::Param<Tensor<1, Int>>,
    constant174: burn::module::Param<Tensor<1, Int>>,
    conv1d2: Conv1d,
    constant178: burn::module::Param<Tensor<2>>,
    layernormalization2: LayerNorm,
    constant181: burn::module::Param<Tensor<1, Int>>,
    layernormalization3: LayerNorm,
    constant184: burn::module::Param<Tensor<1, Int>>,
    linear74: Linear,
    conv1d3: Conv1d,
    constant188: burn::module::Param<Tensor<1>>,
    constant189: burn::module::Param<Tensor<1>>,
    linear75: Linear,
    linear76: Linear,
    linear77: Linear,
    layernormalization4: LayerNorm,
    constant195: burn::module::Param<Tensor<1>>,
    constant196: burn::module::Param<Tensor<1>>,
    constant197: burn::module::Param<Tensor<1>>,
    constant203: burn::module::Param<Tensor<3>>,
    lstm1: BiLstm,
    linear78: Linear,
    layernormalization5: LayerNorm,
    linear79: Linear,
    constant215: burn::module::Param<Tensor<1>>,
    constant216: burn::module::Param<Tensor<1>>,
    constant217: burn::module::Param<Tensor<1>>,
    constant218: burn::module::Param<Tensor<1>>,
    linear80: Linear,
    layernormalization6: LayerNorm,
    linear81: Linear,
    linear82: Linear,
    linear83: Linear,
    linear84: Linear,
    layernormalization7: LayerNorm,
    linear85: Linear,
    linear86: Linear,
    layernormalization8: LayerNorm,
    linear87: Linear,
    linear88: Linear,
    linear89: Linear,
    linear90: Linear,
    layernormalization9: LayerNorm,
    linear91: Linear,
    linear92: Linear,
    layernormalization10: LayerNorm,
    linear93: Linear,
    linear94: Linear,
    linear95: Linear,
    linear96: Linear,
    layernormalization11: LayerNorm,
    linear97: Linear,
    linear98: Linear,
    layernormalization12: LayerNorm,
    linear99: Linear,
    linear100: Linear,
    linear101: Linear,
    linear102: Linear,
    layernormalization13: LayerNorm,
    linear103: Linear,
    linear104: Linear,
    layernormalization14: LayerNorm,
    linear105: Linear,
    linear106: Linear,
    linear107: Linear,
    linear108: Linear,
    layernormalization15: LayerNorm,
    linear109: Linear,
    linear110: Linear,
    layernormalization16: LayerNorm,
    linear111: Linear,
    linear112: Linear,
    linear113: Linear,
    linear114: Linear,
    layernormalization17: LayerNorm,
    linear115: Linear,
    linear116: Linear,
    layernormalization18: LayerNorm,
    linear117: Linear,
    linear118: Linear,
    linear119: Linear,
    linear120: Linear,
    layernormalization19: LayerNorm,
    linear121: Linear,
    linear122: Linear,
    layernormalization20: LayerNorm,
    linear123: Linear,
    linear124: Linear,
    linear125: Linear,
    linear126: Linear,
    layernormalization21: LayerNorm,
    linear127: Linear,
    linear128: Linear,
    layernormalization22: LayerNorm,
    linear129: Linear,
    linear130: Linear,
    linear131: Linear,
    linear132: Linear,
    layernormalization23: LayerNorm,
    linear133: Linear,
    linear134: Linear,
    layernormalization24: LayerNorm,
    linear135: Linear,
    linear136: Linear,
    linear137: Linear,
    linear138: Linear,
    layernormalization25: LayerNorm,
    linear139: Linear,
    linear140: Linear,
    layernormalization26: LayerNorm,
    linear141: Linear,
    linear142: Linear,
    linear143: Linear,
    linear144: Linear,
    layernormalization27: LayerNorm,
    linear145: Linear,
    linear146: Linear,
    layernormalization28: LayerNorm,
    linear147: Linear,
    constant226: burn::module::Param<Tensor<1, Int>>,
    constant227: burn::module::Param<Tensor<1, Int>>,
    lstm2: BiLstm,
    layernormalization29: LayerNorm,
    lstm3: BiLstm,
    layernormalization30: LayerNorm,
    lstm4: BiLstm,
    layernormalization31: LayerNorm,
    lstm5: BiLstm,
    linear148: Linear,
    constant247: burn::module::Param<Tensor<1>>,
    conv1d4: Conv1d,
    lstm6: BiLstm,
    constant253: burn::module::Param<Tensor<1>>,
    conv1d5: Conv1d,
    conv1d6: Conv1d,
    conv1d7: Conv1d,
    conv1d8: Conv1d,
    constant262: burn::module::Param<Tensor<1>>,
    resize1: burn::nn::interpolate::Interpolate1d,
    resize2: burn::nn::interpolate::Interpolate1d,
    conv1d9: Conv1d,
    conv1d10: Conv1d,
    convtranspose1d1: ConvTranspose1d,
    convtranspose1d2: ConvTranspose1d,
    conv1d11: Conv1d,
    conv1d12: Conv1d,
    conv1d13: Conv1d,
    conv1d14: Conv1d,
    conv1d15: Conv1d,
    conv1d16: Conv1d,
    conv1d17: Conv1d,
    conv1d18: Conv1d,
    conv1d19: Conv1d,
    conv1d20: Conv1d,
    conv1d21: Conv1d,
    conv1d22: Conv1d,
    resize3: burn::nn::interpolate::Interpolate1d,
    conv1d23: Conv1d,
    constant297: burn::module::Param<Tensor<3>>,
    constant299: burn::module::Param<Tensor<1>>,
    resize4: burn::nn::interpolate::Interpolate1d,
    constant302: burn::module::Param<Tensor<1>>,
    constant303: burn::module::Param<Tensor<1>>,
    conv1d24: Conv1d,
    constant306: burn::module::Param<Tensor<1>>,
    resize5: burn::nn::interpolate::Interpolate1d,
    constant307: burn::module::Param<Tensor<1>>,
    linear149: Linear,
    constant309: burn::module::Param<Tensor<1>>,
    conv1d25: Conv1d,
    conv1d26: Conv1d,
    constant316: burn::module::Param<Tensor<1>>,
    conv1d27: Conv1d,
    constant320: burn::module::Param<Tensor<1>>,
    conv1d28: Conv1d,
    conv1d29: Conv1d,
    conv1d30: Conv1d,
    conv1d31: Conv1d,
    constant329: burn::module::Param<Tensor<3>>,
    constant330: burn::module::Param<Tensor<3>>,
    constant331: burn::module::Param<Tensor<3>>,
    constant332: burn::module::Param<Tensor<3>>,
    conv1d32: Conv1d,
    conv1d33: Conv1d,
    conv1d34: Conv1d,
    constant339: burn::module::Param<Tensor<3>>,
    constant340: burn::module::Param<Tensor<3>>,
    constant341: burn::module::Param<Tensor<3>>,
    constant342: burn::module::Param<Tensor<3>>,
    conv1d35: Conv1d,
    conv1d36: Conv1d,
    conv1d37: Conv1d,
    conv1d38: Conv1d,
    constant350: burn::module::Param<Tensor<3>>,
    constant351: burn::module::Param<Tensor<3>>,
    conv1d39: Conv1d,
    constant354: burn::module::Param<Tensor<3>>,
    constant355: burn::module::Param<Tensor<3>>,
    conv1d40: Conv1d,
    conv1d41: Conv1d,
    conv1d42: Conv1d,
    constant362: burn::module::Param<Tensor<3>>,
    constant363: burn::module::Param<Tensor<3>>,
    resize6: burn::nn::interpolate::Interpolate1d,
    conv1d43: Conv1d,
    constant365: burn::module::Param<Tensor<3>>,
    constant366: burn::module::Param<Tensor<3>>,
    conv1d44: Conv1d,
    conv1d45: Conv1d,
    convtranspose1d3: ConvTranspose1d,
    conv1d46: Conv1d,
    constant375: burn::module::Param<Tensor<3>>,
    constant376: burn::module::Param<Tensor<3>>,
    constant377: burn::module::Param<Tensor<3>>,
    constant378: burn::module::Param<Tensor<3>>,
    conv1d47: Conv1d,
    conv1d48: Conv1d,
    conv1d49: Conv1d,
    convtranspose1d4: ConvTranspose1d,
    constant387: burn::module::Param<Tensor<3>>,
    constant388: burn::module::Param<Tensor<3>>,
    constant389: burn::module::Param<Tensor<3>>,
    constant390: burn::module::Param<Tensor<3>>,
    conv1d50: Conv1d,
    conv1d51: Conv1d,
    constant395: burn::module::Param<Tensor<3>>,
    constant396: burn::module::Param<Tensor<3>>,
    constant397: burn::module::Param<Tensor<3>>,
    constant398: burn::module::Param<Tensor<3>>,
    constant399: burn::module::Param<Tensor<3>>,
    constant400: burn::module::Param<Tensor<3>>,
    conv1d52: Conv1d,
    conv1d53: Conv1d,
    conv1d54: Conv1d,
    constant407: burn::module::Param<Tensor<3>>,
    constant408: burn::module::Param<Tensor<3>>,
    constant409: burn::module::Param<Tensor<3>>,
    constant410: burn::module::Param<Tensor<3>>,
    constant411: burn::module::Param<Tensor<3>>,
    constant412: burn::module::Param<Tensor<3>>,
    conv1d55: Conv1d,
    conv1d56: Conv1d,
    conv1d57: Conv1d,
    constant419: burn::module::Param<Tensor<3>>,
    constant420: burn::module::Param<Tensor<3>>,
    constant421: burn::module::Param<Tensor<3>>,
    constant422: burn::module::Param<Tensor<3>>,
    constant423: burn::module::Param<Tensor<3>>,
    constant424: burn::module::Param<Tensor<3>>,
    conv1d58: Conv1d,
    conv1d59: Conv1d,
    conv1d60: Conv1d,
    constant431: burn::module::Param<Tensor<3>>,
    constant432: burn::module::Param<Tensor<3>>,
    constant433: burn::module::Param<Tensor<3>>,
    constant434: burn::module::Param<Tensor<3>>,
    constant435: burn::module::Param<Tensor<3>>,
    constant436: burn::module::Param<Tensor<3>>,
    conv1d61: Conv1d,
    conv1d62: Conv1d,
    conv1d63: Conv1d,
    constant443: burn::module::Param<Tensor<3>>,
    constant444: burn::module::Param<Tensor<3>>,
    constant445: burn::module::Param<Tensor<3>>,
    constant446: burn::module::Param<Tensor<3>>,
    constant447: burn::module::Param<Tensor<3>>,
    constant448: burn::module::Param<Tensor<3>>,
    conv1d64: Conv1d,
    conv1d65: Conv1d,
    conv1d66: Conv1d,
    constant455: burn::module::Param<Tensor<3>>,
    constant456: burn::module::Param<Tensor<3>>,
    constant457: burn::module::Param<Tensor<3>>,
    constant458: burn::module::Param<Tensor<3>>,
    constant459: burn::module::Param<Tensor<3>>,
    constant460: burn::module::Param<Tensor<3>>,
    conv1d67: Conv1d,
    conv1d68: Conv1d,
    conv1d69: Conv1d,
    constant467: burn::module::Param<Tensor<1>>,
    convtranspose1d5: ConvTranspose1d,
    device: AllocationDevice,
}
impl Submodule2 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let linear56 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear57 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear58 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear59 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear60 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear61 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear62 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear63 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear64 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear65 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear66 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear67 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear68 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear69 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear70 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear71 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear72 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let linear73 = LinearConfig::new(128, 256).with_bias(true).init(device);
        let conv1d1 = Conv1dConfig::new(512, 512, 5)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(2, 2))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant158: burn::module::Param<Tensor<2, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
                Int,
            >::zeros([1, 512], (device, burn::tensor::DType::I64)),
            device.clone(),
            false,
            [1, 512].into(),
        );
        let constant159: burn::module::Param<Tensor<2, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
                Int,
            >::zeros([1, 512], (device, burn::tensor::DType::I64)),
            device.clone(),
            false,
            [1, 512].into(),
        );
        let constant168: burn::module::Param<Tensor<2>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
            >::zeros([512, 128], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [512, 128].into(),
        );
        let layernormalization1 = LayerNormConfig::new(512)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let constant171: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant172: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
                Int,
            >::zeros([2], (device, burn::tensor::DType::I64)),
            device.clone(),
            false,
            [2].into(),
        );
        let constant174: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
                Int,
            >::zeros([2], (device, burn::tensor::DType::I64)),
            device.clone(),
            false,
            [2].into(),
        );
        let conv1d2 = Conv1dConfig::new(512, 512, 5)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(2, 2))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant178: burn::module::Param<Tensor<2>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                2,
            >::zeros([2, 128], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [2, 128].into(),
        );
        let layernormalization2 = LayerNormConfig::new(512)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let constant181: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
                Int,
            >::zeros([4], (device, burn::tensor::DType::I64)),
            device.clone(),
            false,
            [4].into(),
        );
        let layernormalization3 = LayerNormConfig::new(128)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let constant184: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
                Int,
            >::zeros([4], (device, burn::tensor::DType::I64)),
            device.clone(),
            false,
            [4].into(),
        );
        let linear74 = LinearConfig::new(128, 768).with_bias(false).init(device);
        let conv1d3 = Conv1dConfig::new(512, 512, 5)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(2, 2))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant188: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([768], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [768].into(),
        );
        let constant189: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear75 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear76 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear77 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let layernormalization4 = LayerNormConfig::new(512)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let constant195: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([768], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [768].into(),
        );
        let constant196: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([768], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [768].into(),
        );
        let constant197: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([768], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [768].into(),
        );
        let constant203: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([2, 1, 256], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [2, 1, 256].into(),
        );
        let lstm1 = BiLstmConfig::new(512, 256, true)
            .with_batch_first(false)
            .with_input_forget(false)
            .init(device);
        let linear78 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization5 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear79 = LinearConfig::new(768, 2048).with_bias(true).init(device);
        let constant215: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.5f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant216: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([3f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant217: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.044714998453855515f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant218: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.7978845834732056f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear80 = LinearConfig::new(2048, 768).with_bias(true).init(device);
        let layernormalization6 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear81 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear82 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear83 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear84 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization7 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear85 = LinearConfig::new(768, 2048).with_bias(true).init(device);
        let linear86 = LinearConfig::new(2048, 768).with_bias(true).init(device);
        let layernormalization8 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear87 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear88 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear89 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear90 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization9 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear91 = LinearConfig::new(768, 2048).with_bias(true).init(device);
        let linear92 = LinearConfig::new(2048, 768).with_bias(true).init(device);
        let layernormalization10 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear93 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear94 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear95 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear96 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization11 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear97 = LinearConfig::new(768, 2048).with_bias(true).init(device);
        let linear98 = LinearConfig::new(2048, 768).with_bias(true).init(device);
        let layernormalization12 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear99 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear100 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear101 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear102 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization13 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear103 = LinearConfig::new(768, 2048).with_bias(true).init(device);
        let linear104 = LinearConfig::new(2048, 768).with_bias(true).init(device);
        let layernormalization14 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear105 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear106 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear107 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear108 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization15 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear109 = LinearConfig::new(768, 2048).with_bias(true).init(device);
        let linear110 = LinearConfig::new(2048, 768).with_bias(true).init(device);
        let layernormalization16 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear111 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear112 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear113 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear114 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization17 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear115 = LinearConfig::new(768, 2048).with_bias(true).init(device);
        let linear116 = LinearConfig::new(2048, 768).with_bias(true).init(device);
        let layernormalization18 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear117 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear118 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear119 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear120 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization19 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear121 = LinearConfig::new(768, 2048).with_bias(true).init(device);
        let linear122 = LinearConfig::new(2048, 768).with_bias(true).init(device);
        let layernormalization20 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear123 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear124 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear125 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear126 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization21 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear127 = LinearConfig::new(768, 2048).with_bias(true).init(device);
        let linear128 = LinearConfig::new(2048, 768).with_bias(true).init(device);
        let layernormalization22 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear129 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear130 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear131 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear132 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization23 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear133 = LinearConfig::new(768, 2048).with_bias(true).init(device);
        let linear134 = LinearConfig::new(2048, 768).with_bias(true).init(device);
        let layernormalization24 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear135 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear136 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear137 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear138 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization25 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear139 = LinearConfig::new(768, 2048).with_bias(true).init(device);
        let linear140 = LinearConfig::new(2048, 768).with_bias(true).init(device);
        let layernormalization26 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear141 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear142 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear143 = LinearConfig::new(768, 768).with_bias(false).init(device);
        let linear144 = LinearConfig::new(768, 768).with_bias(true).init(device);
        let layernormalization27 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear145 = LinearConfig::new(768, 2048).with_bias(true).init(device);
        let linear146 = LinearConfig::new(2048, 768).with_bias(true).init(device);
        let layernormalization28 = LayerNormConfig::new(768)
            .with_epsilon(0.0000000000009999999960041972f64)
            .with_bias(true)
            .init(device);
        let linear147 = LinearConfig::new(768, 512).with_bias(true).init(device);
        let constant226: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
                Int,
            >::zeros([3], (device, burn::tensor::DType::I64)),
            device.clone(),
            false,
            [3].into(),
        );
        let constant227: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
                Int,
            >::zeros([3], (device, burn::tensor::DType::I64)),
            device.clone(),
            false,
            [3].into(),
        );
        let lstm2 = BiLstmConfig::new(640, 256, true)
            .with_batch_first(false)
            .with_input_forget(false)
            .init(device);
        let layernormalization29 = LayerNormConfig::new(512)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let lstm3 = BiLstmConfig::new(640, 256, true)
            .with_batch_first(false)
            .with_input_forget(false)
            .init(device);
        let layernormalization30 = LayerNormConfig::new(512)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let lstm4 = BiLstmConfig::new(640, 256, true)
            .with_batch_first(false)
            .with_input_forget(false)
            .init(device);
        let layernormalization31 = LayerNormConfig::new(512)
            .with_epsilon(0.000009999999747378752f64)
            .with_bias(true)
            .init(device);
        let lstm5 = BiLstmConfig::new(640, 256, true)
            .with_batch_first(false)
            .with_input_forget(false)
            .init(device);
        let linear148 = LinearConfig::new(512, 50).with_bias(true).init(device);
        let constant247: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1].into(),
        );
        let conv1d4 = Conv1dConfig::new(512, 64, 1)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let lstm6 = BiLstmConfig::new(640, 256, true)
            .with_batch_first(false)
            .with_input_forget(false)
            .init(device);
        let constant253: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.000009999999747378752f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let conv1d5 = Conv1dConfig::new(512, 512, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d6 = Conv1dConfig::new(512, 512, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d7 = Conv1dConfig::new(512, 512, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d8 = Conv1dConfig::new(512, 512, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant262: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([1.4142135381698608f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let resize1 = burn::nn::interpolate::Interpolate1dConfig::new()
            .with_output_size(None)
            .with_scale_factor(Some(2.0))
            .with_mode(burn::nn::interpolate::InterpolateMode::Nearest)
            .init();
        let resize2 = burn::nn::interpolate::Interpolate1dConfig::new()
            .with_output_size(None)
            .with_scale_factor(Some(2.0))
            .with_mode(burn::nn::interpolate::InterpolateMode::Nearest)
            .init();
        let conv1d9 = Conv1dConfig::new(512, 256, 1)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let conv1d10 = Conv1dConfig::new(512, 256, 1)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let convtranspose1d1 = ConvTranspose1dConfig::new([512, 512], 3)
            .with_stride(2)
            .with_padding(1)
            .with_padding_out(1)
            .with_dilation(1)
            .with_groups(512)
            .with_bias(true)
            .init(device);
        let convtranspose1d2 = ConvTranspose1dConfig::new([512, 512], 3)
            .with_stride(2)
            .with_padding(1)
            .with_padding_out(1)
            .with_dilation(1)
            .with_groups(512)
            .with_bias(true)
            .init(device);
        let conv1d11 = Conv1dConfig::new(512, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d12 = Conv1dConfig::new(512, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d13 = Conv1dConfig::new(256, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d14 = Conv1dConfig::new(256, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d15 = Conv1dConfig::new(256, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d16 = Conv1dConfig::new(256, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d17 = Conv1dConfig::new(256, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d18 = Conv1dConfig::new(256, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d19 = Conv1dConfig::new(256, 1, 1)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d20 = Conv1dConfig::new(256, 1, 1)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d21 = Conv1dConfig::new(1, 1, 3)
            .with_stride(2)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d22 = Conv1dConfig::new(1, 1, 3)
            .with_stride(2)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let resize3 = burn::nn::interpolate::Interpolate1dConfig::new()
            .with_output_size(None)
            .with_scale_factor(Some(300.0))
            .with_mode(burn::nn::interpolate::InterpolateMode::Nearest)
            .init();
        let conv1d23 = Conv1dConfig::new(514, 1024, 1)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let constant297: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 1, 9], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 1, 9].into(),
        );
        let constant299: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([24000f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let resize4 = burn::nn::interpolate::Interpolate1dConfig::new()
            .with_output_size(None)
            .with_scale_factor(Some(0.0033333334))
            .with_mode(burn::nn::interpolate::InterpolateMode::Linear {
                coordinate_transform: burn::tensor::ops::CoordinateTransformMode::HalfPixel,
            })
            .init();
        let constant302: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([2f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let constant303: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([3.1415927410125732f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let conv1d24 = Conv1dConfig::new(514, 1024, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant306: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([300f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let resize5 = burn::nn::interpolate::Interpolate1dConfig::new()
            .with_output_size(None)
            .with_scale_factor(Some(300.0))
            .with_mode(burn::nn::interpolate::InterpolateMode::Linear {
                coordinate_transform: burn::tensor::ops::CoordinateTransformMode::HalfPixel,
            })
            .init();
        let constant307: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([0.10000000149011612f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let linear149 = LinearConfig::new(9, 1).with_bias(false).init(device);
        let constant309: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1].into(),
        );
        let conv1d25 = Conv1dConfig::new(1024, 1024, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d26 = Conv1dConfig::new(1090, 1024, 1)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let constant316: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([20], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [20].into(),
        );
        let conv1d27 = Conv1dConfig::new(1090, 1024, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant320: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([2f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let conv1d28 = Conv1dConfig::new(22, 256, 12)
            .with_stride(6)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d29 = Conv1dConfig::new(22, 128, 1)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d30 = Conv1dConfig::new(1024, 1024, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d31 = Conv1dConfig::new(1090, 1024, 1)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let constant329: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant330: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant331: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant332: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let conv1d32 = Conv1dConfig::new(256, 256, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d33 = Conv1dConfig::new(128, 128, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d34 = Conv1dConfig::new(1090, 1024, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant339: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant340: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant341: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant342: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let conv1d35 = Conv1dConfig::new(1024, 1024, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d36 = Conv1dConfig::new(256, 256, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d37 = Conv1dConfig::new(128, 128, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d38 = Conv1dConfig::new(1090, 1024, 1)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let constant350: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant351: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let conv1d39 = Conv1dConfig::new(1090, 1024, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant354: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant355: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let conv1d40 = Conv1dConfig::new(256, 256, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(9, 9))
            .with_dilation(3)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d41 = Conv1dConfig::new(128, 128, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(15, 15))
            .with_dilation(3)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d42 = Conv1dConfig::new(1024, 1024, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant362: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant363: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let resize6 = burn::nn::interpolate::Interpolate1dConfig::new()
            .with_output_size(None)
            .with_scale_factor(Some(2.0))
            .with_mode(burn::nn::interpolate::InterpolateMode::Nearest)
            .init();
        let conv1d43 = Conv1dConfig::new(1090, 512, 1)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let constant365: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant366: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let conv1d44 = Conv1dConfig::new(256, 256, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d45 = Conv1dConfig::new(128, 128, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let convtranspose1d3 = ConvTranspose1dConfig::new([1090, 1090], 3)
            .with_stride(2)
            .with_padding(1)
            .with_padding_out(1)
            .with_dilation(1)
            .with_groups(1090)
            .with_bias(true)
            .init(device);
        let conv1d46 = Conv1dConfig::new(1090, 512, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant375: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant376: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant377: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant378: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let conv1d47 = Conv1dConfig::new(256, 256, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(15, 15))
            .with_dilation(5)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d48 = Conv1dConfig::new(128, 128, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(25, 25))
            .with_dilation(5)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d49 = Conv1dConfig::new(512, 512, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let convtranspose1d4 = ConvTranspose1dConfig::new([512, 256], 20)
            .with_stride(10)
            .with_padding(5)
            .with_padding_out(0)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant387: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant388: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant389: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant390: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let conv1d50 = Conv1dConfig::new(256, 256, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d51 = Conv1dConfig::new(128, 128, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant395: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant396: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant397: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant398: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant399: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant400: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let conv1d52 = Conv1dConfig::new(256, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d53 = Conv1dConfig::new(256, 256, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d54 = Conv1dConfig::new(256, 256, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant407: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant408: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant409: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant410: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant411: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant412: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let conv1d55 = Conv1dConfig::new(256, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d56 = Conv1dConfig::new(256, 256, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d57 = Conv1dConfig::new(256, 256, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant419: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant420: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant421: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant422: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant423: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant424: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let conv1d58 = Conv1dConfig::new(256, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(3)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d59 = Conv1dConfig::new(256, 256, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(9, 9))
            .with_dilation(3)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d60 = Conv1dConfig::new(256, 256, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(15, 15))
            .with_dilation(3)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant431: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant432: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant433: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant434: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant435: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant436: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let conv1d61 = Conv1dConfig::new(256, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d62 = Conv1dConfig::new(256, 256, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d63 = Conv1dConfig::new(256, 256, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant443: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant444: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant445: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant446: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant447: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant448: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let conv1d64 = Conv1dConfig::new(256, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(5)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d65 = Conv1dConfig::new(256, 256, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(15, 15))
            .with_dilation(5)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d66 = Conv1dConfig::new(256, 256, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(25, 25))
            .with_dilation(5)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant455: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant456: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant457: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant458: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant459: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let constant460: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 256, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 256, 1].into(),
        );
        let conv1d67 = Conv1dConfig::new(256, 256, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d68 = Conv1dConfig::new(256, 256, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d69 = Conv1dConfig::new(256, 256, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant467: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([3f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        let convtranspose1d5 = ConvTranspose1dConfig::new([256, 128], 12)
            .with_stride(6)
            .with_padding(3)
            .with_padding_out(0)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        Self {
            linear56,
            linear57,
            linear58,
            linear59,
            linear60,
            linear61,
            linear62,
            linear63,
            linear64,
            linear65,
            linear66,
            linear67,
            linear68,
            linear69,
            linear70,
            linear71,
            linear72,
            linear73,
            conv1d1,
            constant158,
            constant159,
            constant168,
            layernormalization1,
            constant171,
            constant172,
            constant174,
            conv1d2,
            constant178,
            layernormalization2,
            constant181,
            layernormalization3,
            constant184,
            linear74,
            conv1d3,
            constant188,
            constant189,
            linear75,
            linear76,
            linear77,
            layernormalization4,
            constant195,
            constant196,
            constant197,
            constant203,
            lstm1,
            linear78,
            layernormalization5,
            linear79,
            constant215,
            constant216,
            constant217,
            constant218,
            linear80,
            layernormalization6,
            linear81,
            linear82,
            linear83,
            linear84,
            layernormalization7,
            linear85,
            linear86,
            layernormalization8,
            linear87,
            linear88,
            linear89,
            linear90,
            layernormalization9,
            linear91,
            linear92,
            layernormalization10,
            linear93,
            linear94,
            linear95,
            linear96,
            layernormalization11,
            linear97,
            linear98,
            layernormalization12,
            linear99,
            linear100,
            linear101,
            linear102,
            layernormalization13,
            linear103,
            linear104,
            layernormalization14,
            linear105,
            linear106,
            linear107,
            linear108,
            layernormalization15,
            linear109,
            linear110,
            layernormalization16,
            linear111,
            linear112,
            linear113,
            linear114,
            layernormalization17,
            linear115,
            linear116,
            layernormalization18,
            linear117,
            linear118,
            linear119,
            linear120,
            layernormalization19,
            linear121,
            linear122,
            layernormalization20,
            linear123,
            linear124,
            linear125,
            linear126,
            layernormalization21,
            linear127,
            linear128,
            layernormalization22,
            linear129,
            linear130,
            linear131,
            linear132,
            layernormalization23,
            linear133,
            linear134,
            layernormalization24,
            linear135,
            linear136,
            linear137,
            linear138,
            layernormalization25,
            linear139,
            linear140,
            layernormalization26,
            linear141,
            linear142,
            linear143,
            linear144,
            layernormalization27,
            linear145,
            linear146,
            layernormalization28,
            linear147,
            constant226,
            constant227,
            lstm2,
            layernormalization29,
            lstm3,
            layernormalization30,
            lstm4,
            layernormalization31,
            lstm5,
            linear148,
            constant247,
            conv1d4,
            lstm6,
            constant253,
            conv1d5,
            conv1d6,
            conv1d7,
            conv1d8,
            constant262,
            resize1,
            resize2,
            conv1d9,
            conv1d10,
            convtranspose1d1,
            convtranspose1d2,
            conv1d11,
            conv1d12,
            conv1d13,
            conv1d14,
            conv1d15,
            conv1d16,
            conv1d17,
            conv1d18,
            conv1d19,
            conv1d20,
            conv1d21,
            conv1d22,
            resize3,
            conv1d23,
            constant297,
            constant299,
            resize4,
            constant302,
            constant303,
            conv1d24,
            constant306,
            resize5,
            constant307,
            linear149,
            constant309,
            conv1d25,
            conv1d26,
            constant316,
            conv1d27,
            constant320,
            conv1d28,
            conv1d29,
            conv1d30,
            conv1d31,
            constant329,
            constant330,
            constant331,
            constant332,
            conv1d32,
            conv1d33,
            conv1d34,
            constant339,
            constant340,
            constant341,
            constant342,
            conv1d35,
            conv1d36,
            conv1d37,
            conv1d38,
            constant350,
            constant351,
            conv1d39,
            constant354,
            constant355,
            conv1d40,
            conv1d41,
            conv1d42,
            constant362,
            constant363,
            resize6,
            conv1d43,
            constant365,
            constant366,
            conv1d44,
            conv1d45,
            convtranspose1d3,
            conv1d46,
            constant375,
            constant376,
            constant377,
            constant378,
            conv1d47,
            conv1d48,
            conv1d49,
            convtranspose1d4,
            constant387,
            constant388,
            constant389,
            constant390,
            conv1d50,
            conv1d51,
            constant395,
            constant396,
            constant397,
            constant398,
            constant399,
            constant400,
            conv1d52,
            conv1d53,
            conv1d54,
            constant407,
            constant408,
            constant409,
            constant410,
            constant411,
            constant412,
            conv1d55,
            conv1d56,
            conv1d57,
            constant419,
            constant420,
            constant421,
            constant422,
            constant423,
            constant424,
            conv1d58,
            conv1d59,
            conv1d60,
            constant431,
            constant432,
            constant433,
            constant434,
            constant435,
            constant436,
            conv1d61,
            conv1d62,
            conv1d63,
            constant443,
            constant444,
            constant445,
            constant446,
            constant447,
            constant448,
            conv1d64,
            conv1d65,
            conv1d66,
            constant455,
            constant456,
            constant457,
            constant458,
            constant459,
            constant460,
            conv1d67,
            conv1d68,
            conv1d69,
            constant467,
            convtranspose1d5,
            device: AllocationDevice(device.clone()),
        }
    }
    #[allow(dead_code)]
    fn device(&self) -> &Device {
        &self.device.0
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    /// # Arguments
    /// - `slice2_out1`: expected dtype `DType::F32`
    /// - `linear1_out1`: expected dtype `DType::F32`
    /// - `linear2_out1`: expected dtype `DType::F32`
    /// - `linear3_out1`: expected dtype `DType::F32`
    /// - `linear4_out1`: expected dtype `DType::F32`
    /// - `linear5_out1`: expected dtype `DType::F32`
    /// - `linear6_out1`: expected dtype `DType::F32`
    /// - `linear7_out1`: expected dtype `DType::F32`
    /// - `linear8_out1`: expected dtype `DType::F32`
    /// - `linear9_out1`: expected dtype `DType::F32`
    /// - `linear10_out1`: expected dtype `DType::F32`
    /// - `linear11_out1`: expected dtype `DType::F32`
    /// - `linear12_out1`: expected dtype `DType::F32`
    /// - `linear13_out1`: expected dtype `DType::F32`
    /// - `linear14_out1`: expected dtype `DType::F32`
    /// - `linear15_out1`: expected dtype `DType::F32`
    /// - `linear16_out1`: expected dtype `DType::F32`
    /// - `linear17_out1`: expected dtype `DType::F32`
    /// - `linear18_out1`: expected dtype `DType::F32`
    /// - `linear19_out1`: expected dtype `DType::F32`
    /// - `linear20_out1`: expected dtype `DType::F32`
    /// - `linear21_out1`: expected dtype `DType::F32`
    /// - `linear22_out1`: expected dtype `DType::F32`
    /// - `linear23_out1`: expected dtype `DType::F32`
    /// - `linear24_out1`: expected dtype `DType::F32`
    /// - `linear25_out1`: expected dtype `DType::F32`
    /// - `linear26_out1`: expected dtype `DType::F32`
    /// - `linear27_out1`: expected dtype `DType::F32`
    /// - `linear28_out1`: expected dtype `DType::F32`
    /// - `linear29_out1`: expected dtype `DType::F32`
    /// - `linear30_out1`: expected dtype `DType::F32`
    /// - `linear31_out1`: expected dtype `DType::F32`
    /// - `linear32_out1`: expected dtype `DType::F32`
    /// - `linear33_out1`: expected dtype `DType::F32`
    /// - `linear34_out1`: expected dtype `DType::F32`
    /// - `linear35_out1`: expected dtype `DType::F32`
    /// - `linear36_out1`: expected dtype `DType::F32`
    /// - `linear37_out1`: expected dtype `DType::F32`
    /// - `linear38_out1`: expected dtype `DType::F32`
    /// - `linear39_out1`: expected dtype `DType::F32`
    /// - `linear40_out1`: expected dtype `DType::F32`
    /// - `linear41_out1`: expected dtype `DType::F32`
    /// - `linear42_out1`: expected dtype `DType::F32`
    /// - `linear43_out1`: expected dtype `DType::F32`
    /// - `linear44_out1`: expected dtype `DType::F32`
    /// - `linear45_out1`: expected dtype `DType::F32`
    /// - `linear46_out1`: expected dtype `DType::F32`
    /// - `linear47_out1`: expected dtype `DType::F32`
    /// - `linear48_out1`: expected dtype `DType::F32`
    /// - `linear49_out1`: expected dtype `DType::F32`
    /// - `linear50_out1`: expected dtype `DType::F32`
    /// - `linear51_out1`: expected dtype `DType::F32`
    /// - `linear52_out1`: expected dtype `DType::F32`
    /// - `linear53_out1`: expected dtype `DType::F32`
    /// - `linear54_out1`: expected dtype `DType::F32`
    /// - `linear55_out1`: expected dtype `DType::F32`
    /// - `transpose1_out1`: expected dtype `DType::F32`
    /// - `gather1_out1`: expected dtype `DType::F32`
    /// - `slice1_out1`: expected dtype `DType::F32`
    /// - `speed`: expected dtype `DType::F32`
    pub fn forward(
        &self,
        slice2_out1: Tensor<2>,
        gather3_out1: i64,
        linear1_out1: Tensor<2>,
        linear2_out1: Tensor<2>,
        linear3_out1: Tensor<2>,
        linear4_out1: Tensor<2>,
        linear5_out1: Tensor<2>,
        linear6_out1: Tensor<2>,
        linear7_out1: Tensor<2>,
        linear8_out1: Tensor<2>,
        linear9_out1: Tensor<2>,
        linear10_out1: Tensor<2>,
        linear11_out1: Tensor<2>,
        linear12_out1: Tensor<2>,
        linear13_out1: Tensor<2>,
        linear14_out1: Tensor<2>,
        linear15_out1: Tensor<2>,
        linear16_out1: Tensor<2>,
        linear17_out1: Tensor<2>,
        linear18_out1: Tensor<2>,
        linear19_out1: Tensor<2>,
        linear20_out1: Tensor<2>,
        linear21_out1: Tensor<2>,
        linear22_out1: Tensor<2>,
        linear23_out1: Tensor<2>,
        linear24_out1: Tensor<2>,
        linear25_out1: Tensor<2>,
        linear26_out1: Tensor<2>,
        linear27_out1: Tensor<2>,
        linear28_out1: Tensor<2>,
        linear29_out1: Tensor<2>,
        linear30_out1: Tensor<2>,
        linear31_out1: Tensor<2>,
        linear32_out1: Tensor<2>,
        linear33_out1: Tensor<2>,
        linear34_out1: Tensor<2>,
        linear35_out1: Tensor<2>,
        linear36_out1: Tensor<2>,
        linear37_out1: Tensor<2>,
        linear38_out1: Tensor<2>,
        linear39_out1: Tensor<2>,
        linear40_out1: Tensor<2>,
        linear41_out1: Tensor<2>,
        linear42_out1: Tensor<2>,
        linear43_out1: Tensor<2>,
        linear44_out1: Tensor<2>,
        linear45_out1: Tensor<2>,
        linear46_out1: Tensor<2>,
        linear47_out1: Tensor<2>,
        linear48_out1: Tensor<2>,
        linear49_out1: Tensor<2>,
        linear50_out1: Tensor<2>,
        linear51_out1: Tensor<2>,
        linear52_out1: Tensor<2>,
        linear53_out1: Tensor<2>,
        linear54_out1: Tensor<2>,
        linear55_out1: Tensor<2>,
        transpose1_out1: Tensor<3>,
        gather1_out1: Tensor<3>,
        slice1_out1: Tensor<2>,
        speed: Tensor<1>,
    ) -> (
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<1>,
        Tensor<1>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<3>,
        Tensor<1>,
        Tensor<1, Int>,
        Tensor<1, Int>,
    ) {
        let linear56_out1 = self.linear56.forward(slice2_out1.clone());
        let linear57_out1 = self.linear57.forward(slice2_out1.clone());
        let linear58_out1 = self.linear58.forward(slice2_out1.clone());
        let linear59_out1 = self.linear59.forward(slice2_out1.clone());
        let linear60_out1 = self.linear60.forward(slice2_out1.clone());
        let linear61_out1 = self.linear61.forward(slice2_out1.clone());
        let linear62_out1 = self.linear62.forward(slice2_out1.clone());
        let linear63_out1 = self.linear63.forward(slice2_out1.clone());
        let linear64_out1 = self.linear64.forward(slice2_out1.clone());
        let linear65_out1 = self.linear65.forward(slice2_out1.clone());
        let linear66_out1 = self.linear66.forward(slice2_out1.clone());
        let linear67_out1 = self.linear67.forward(slice2_out1.clone());
        let linear68_out1 = self.linear68.forward(slice2_out1.clone());
        let linear69_out1 = self.linear69.forward(slice2_out1.clone());
        let linear70_out1 = self.linear70.forward(slice2_out1.clone());
        let linear71_out1 = self.linear71.forward(slice2_out1.clone());
        let linear72_out1 = self.linear72.forward(slice2_out1.clone());
        let linear73_out1 = self.linear73.forward(slice2_out1);
        let unsqueeze1_out1 = [gather3_out1 as i64];
        let unsqueeze2_out1: Tensor<3> = linear1_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze3_out1: Tensor<3> = linear2_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze4_out1: Tensor<3> = linear3_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze5_out1: Tensor<3> = linear4_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze6_out1: Tensor<3> = linear5_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze7_out1: Tensor<3> = linear6_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze8_out1: Tensor<3> = linear7_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze9_out1: Tensor<3> = linear8_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze10_out1: Tensor<3> = linear9_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze11_out1: Tensor<3> = linear10_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze12_out1: Tensor<3> = linear11_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze13_out1: Tensor<3> = linear12_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze14_out1: Tensor<3> = linear13_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze15_out1: Tensor<3> = linear14_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze16_out1: Tensor<3> = linear15_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze17_out1: Tensor<3> = linear16_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze18_out1: Tensor<3> = linear17_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze19_out1: Tensor<3> = linear18_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze20_out1: Tensor<3> = linear19_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze21_out1: Tensor<3> = linear20_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze22_out1: Tensor<3> = linear21_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze23_out1: Tensor<3> = linear22_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze24_out1: Tensor<3> = linear23_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze25_out1: Tensor<3> = linear24_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze26_out1: Tensor<3> = linear25_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze27_out1: Tensor<3> = linear26_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze28_out1: Tensor<3> = linear27_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze29_out1: Tensor<3> = linear28_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze30_out1: Tensor<3> = linear29_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze31_out1: Tensor<3> = linear30_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze32_out1: Tensor<3> = linear31_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze33_out1: Tensor<3> = linear32_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze34_out1: Tensor<3> = linear33_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze35_out1: Tensor<3> = linear34_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze36_out1: Tensor<3> = linear35_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze37_out1: Tensor<3> = linear36_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze38_out1: Tensor<3> = linear37_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze39_out1: Tensor<3> = linear38_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze40_out1: Tensor<3> = linear39_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze41_out1: Tensor<3> = linear40_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze42_out1: Tensor<3> = linear41_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze43_out1: Tensor<3> = linear42_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze44_out1: Tensor<3> = linear43_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze45_out1: Tensor<3> = linear44_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze46_out1: Tensor<3> = linear45_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze47_out1: Tensor<3> = linear46_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze48_out1: Tensor<3> = linear47_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze49_out1: Tensor<3> = linear48_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze50_out1: Tensor<3> = linear49_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze51_out1: Tensor<3> = linear50_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze52_out1: Tensor<3> = linear51_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze53_out1: Tensor<3> = linear52_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze54_out1: Tensor<3> = linear53_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze55_out1: Tensor<3> = linear54_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze56_out1: Tensor<3> = linear55_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze57_out1: Tensor<3> = linear56_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze58_out1: Tensor<3> = linear57_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze59_out1: Tensor<3> = linear58_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze60_out1: Tensor<3> = linear59_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze61_out1: Tensor<3> = linear60_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze62_out1: Tensor<3> = linear61_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze63_out1: Tensor<3> = linear62_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze64_out1: Tensor<3> = linear63_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze65_out1: Tensor<3> = linear64_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze66_out1: Tensor<3> = linear65_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze67_out1: Tensor<3> = linear66_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze68_out1: Tensor<3> = linear67_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze69_out1: Tensor<3> = linear68_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze70_out1: Tensor<3> = linear69_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze71_out1: Tensor<3> = linear70_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze72_out1: Tensor<3> = linear71_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze73_out1: Tensor<3> = linear72_out1.unsqueeze_dims::<3>(&[2]);
        let unsqueeze74_out1: Tensor<3> = linear73_out1.unsqueeze_dims::<3>(&[2]);
        let conv1d1_out1 = self.conv1d1.forward(transpose1_out1);
        let constant157_out1: [i64; 1] = [1i64];
        let concat1_out1: [i64; 2usize] = [&constant157_out1[..], &unsqueeze1_out1[..]]
            .concat()
            .try_into()
            .unwrap();
        let constant158_out1 = self.constant158.val();
        let slice3_out1 = constant158_out1.slice(s![.., 0..unsqueeze1_out1[0]]);
        let constant159_out1 = self.constant159.val();
        let slice4_out1 = constant159_out1.slice(s![.., 0..unsqueeze1_out1[0]]);
        let transpose2_out1 = conv1d1_out1.permute([0, 2, 1]);
        let slice5_out1 = unsqueeze2_out1.clone().slice(s![.., 0..512, ..]);
        let slice6_out1 = unsqueeze2_out1.slice(s![.., 512..1024, ..]);
        let slice7_out1 = unsqueeze3_out1.clone().slice(s![.., 0..512, ..]);
        let slice8_out1 = unsqueeze3_out1.slice(s![.., 512..1024, ..]);
        let slice9_out1 = unsqueeze4_out1.clone().slice(s![.., 0..512, ..]);
        let slice10_out1 = unsqueeze4_out1.slice(s![.., 512..1024, ..]);
        let slice11_out1 = unsqueeze5_out1.clone().slice(s![.., 0..512, ..]);
        let slice12_out1 = unsqueeze5_out1.slice(s![.., 512..1024, ..]);
        let slice13_out1 = unsqueeze6_out1.clone().slice(s![.., 0..512, ..]);
        let slice14_out1 = unsqueeze6_out1.slice(s![.., 512..1024, ..]);
        let slice15_out1 = unsqueeze7_out1.clone().slice(s![.., 0..512, ..]);
        let slice16_out1 = unsqueeze7_out1.slice(s![.., 512..1024, ..]);
        let slice17_out1 = unsqueeze8_out1.clone().slice(s![.., 0..256, ..]);
        let slice18_out1 = unsqueeze8_out1.slice(s![.., 256..512, ..]);
        let slice19_out1 = unsqueeze9_out1.clone().slice(s![.., 0..256, ..]);
        let slice20_out1 = unsqueeze9_out1.slice(s![.., 256..512, ..]);
        let slice21_out1 = unsqueeze10_out1.clone().slice(s![.., 0..256, ..]);
        let slice22_out1 = unsqueeze10_out1.slice(s![.., 256..512, ..]);
        let slice23_out1 = unsqueeze11_out1.clone().slice(s![.., 0..512, ..]);
        let slice24_out1 = unsqueeze11_out1.slice(s![.., 512..1024, ..]);
        let slice25_out1 = unsqueeze12_out1.clone().slice(s![.., 0..512, ..]);
        let slice26_out1 = unsqueeze12_out1.slice(s![.., 512..1024, ..]);
        let slice27_out1 = unsqueeze13_out1.clone().slice(s![.., 0..512, ..]);
        let slice28_out1 = unsqueeze13_out1.slice(s![.., 512..1024, ..]);
        let slice29_out1 = unsqueeze14_out1.clone().slice(s![.., 0..256, ..]);
        let slice30_out1 = unsqueeze14_out1.slice(s![.., 256..512, ..]);
        let slice31_out1 = unsqueeze15_out1.clone().slice(s![.., 0..256, ..]);
        let slice32_out1 = unsqueeze15_out1.slice(s![.., 256..512, ..]);
        let slice33_out1 = unsqueeze16_out1.clone().slice(s![.., 0..256, ..]);
        let slice34_out1 = unsqueeze16_out1.slice(s![.., 256..512, ..]);
        let slice35_out1 = unsqueeze17_out1.clone().slice(s![.., 0..514, ..]);
        let slice36_out1 = unsqueeze17_out1.slice(s![.., 514..1028, ..]);
        let slice37_out1 = unsqueeze18_out1.clone().slice(s![.., 0..1024, ..]);
        let slice38_out1 = unsqueeze18_out1.slice(s![.., 1024..2048, ..]);
        let slice39_out1 = unsqueeze19_out1.clone().slice(s![.., 0..1090, ..]);
        let slice40_out1 = unsqueeze19_out1.slice(s![.., 1090..2180, ..]);
        let slice41_out1 = unsqueeze20_out1.clone().slice(s![.., 0..1024, ..]);
        let slice42_out1 = unsqueeze20_out1.slice(s![.., 1024..2048, ..]);
        let slice43_out1 = unsqueeze21_out1.clone().slice(s![.., 0..1090, ..]);
        let slice44_out1 = unsqueeze21_out1.slice(s![.., 1090..2180, ..]);
        let slice45_out1 = unsqueeze22_out1.clone().slice(s![.., 0..1024, ..]);
        let slice46_out1 = unsqueeze22_out1.slice(s![.., 1024..2048, ..]);
        let slice47_out1 = unsqueeze23_out1.clone().slice(s![.., 0..1090, ..]);
        let slice48_out1 = unsqueeze23_out1.slice(s![.., 1090..2180, ..]);
        let slice49_out1 = unsqueeze24_out1.clone().slice(s![.., 0..1024, ..]);
        let slice50_out1 = unsqueeze24_out1.slice(s![.., 1024..2048, ..]);
        let slice51_out1 = unsqueeze25_out1.clone().slice(s![.., 0..1090, ..]);
        let slice52_out1 = unsqueeze25_out1.slice(s![.., 1090..2180, ..]);
        let slice53_out1 = unsqueeze26_out1.clone().slice(s![.., 0..512, ..]);
        let slice54_out1 = unsqueeze26_out1.slice(s![.., 512..1024, ..]);
        let slice55_out1 = unsqueeze27_out1.clone().slice(s![.., 0..256, ..]);
        let slice56_out1 = unsqueeze27_out1.slice(s![.., 256..512, ..]);
        let slice57_out1 = unsqueeze28_out1.clone().slice(s![.., 0..256, ..]);
        let slice58_out1 = unsqueeze28_out1.slice(s![.., 256..512, ..]);
        let slice59_out1 = unsqueeze29_out1.clone().slice(s![.., 0..256, ..]);
        let slice60_out1 = unsqueeze29_out1.slice(s![.., 256..512, ..]);
        let slice61_out1 = unsqueeze30_out1.clone().slice(s![.., 0..256, ..]);
        let slice62_out1 = unsqueeze30_out1.slice(s![.., 256..512, ..]);
        let slice63_out1 = unsqueeze31_out1.clone().slice(s![.., 0..256, ..]);
        let slice64_out1 = unsqueeze31_out1.slice(s![.., 256..512, ..]);
        let slice65_out1 = unsqueeze32_out1.clone().slice(s![.., 0..256, ..]);
        let slice66_out1 = unsqueeze32_out1.slice(s![.., 256..512, ..]);
        let slice67_out1 = unsqueeze33_out1.clone().slice(s![.., 0..256, ..]);
        let slice68_out1 = unsqueeze33_out1.slice(s![.., 256..512, ..]);
        let slice69_out1 = unsqueeze34_out1.clone().slice(s![.., 0..256, ..]);
        let slice70_out1 = unsqueeze34_out1.slice(s![.., 256..512, ..]);
        let slice71_out1 = unsqueeze35_out1.clone().slice(s![.., 0..256, ..]);
        let slice72_out1 = unsqueeze35_out1.slice(s![.., 256..512, ..]);
        let slice73_out1 = unsqueeze36_out1.clone().slice(s![.., 0..256, ..]);
        let slice74_out1 = unsqueeze36_out1.slice(s![.., 256..512, ..]);
        let slice75_out1 = unsqueeze37_out1.clone().slice(s![.., 0..256, ..]);
        let slice76_out1 = unsqueeze37_out1.slice(s![.., 256..512, ..]);
        let slice77_out1 = unsqueeze38_out1.clone().slice(s![.., 0..256, ..]);
        let slice78_out1 = unsqueeze38_out1.slice(s![.., 256..512, ..]);
        let slice79_out1 = unsqueeze39_out1.clone().slice(s![.., 0..256, ..]);
        let slice80_out1 = unsqueeze39_out1.slice(s![.., 256..512, ..]);
        let slice81_out1 = unsqueeze40_out1.clone().slice(s![.., 0..256, ..]);
        let slice82_out1 = unsqueeze40_out1.slice(s![.., 256..512, ..]);
        let slice83_out1 = unsqueeze41_out1.clone().slice(s![.., 0..256, ..]);
        let slice84_out1 = unsqueeze41_out1.slice(s![.., 256..512, ..]);
        let slice85_out1 = unsqueeze42_out1.clone().slice(s![.., 0..256, ..]);
        let slice86_out1 = unsqueeze42_out1.slice(s![.., 256..512, ..]);
        let slice87_out1 = unsqueeze43_out1.clone().slice(s![.., 0..256, ..]);
        let slice88_out1 = unsqueeze43_out1.slice(s![.., 256..512, ..]);
        let slice89_out1 = unsqueeze44_out1.clone().slice(s![.., 0..256, ..]);
        let slice90_out1 = unsqueeze44_out1.slice(s![.., 256..512, ..]);
        let slice91_out1 = unsqueeze45_out1.clone().slice(s![.., 0..256, ..]);
        let slice92_out1 = unsqueeze45_out1.slice(s![.., 256..512, ..]);
        let slice93_out1 = unsqueeze46_out1.clone().slice(s![.., 0..256, ..]);
        let slice94_out1 = unsqueeze46_out1.slice(s![.., 256..512, ..]);
        let slice95_out1 = unsqueeze47_out1.clone().slice(s![.., 0..256, ..]);
        let slice96_out1 = unsqueeze47_out1.slice(s![.., 256..512, ..]);
        let slice97_out1 = unsqueeze48_out1.clone().slice(s![.., 0..256, ..]);
        let slice98_out1 = unsqueeze48_out1.slice(s![.., 256..512, ..]);
        let slice99_out1 = unsqueeze49_out1.clone().slice(s![.., 0..256, ..]);
        let slice100_out1 = unsqueeze49_out1.slice(s![.., 256..512, ..]);
        let slice101_out1 = unsqueeze50_out1.clone().slice(s![.., 0..256, ..]);
        let slice102_out1 = unsqueeze50_out1.slice(s![.., 256..512, ..]);
        let slice103_out1 = unsqueeze51_out1.clone().slice(s![.., 0..128, ..]);
        let slice104_out1 = unsqueeze51_out1.slice(s![.., 128..256, ..]);
        let slice105_out1 = unsqueeze52_out1.clone().slice(s![.., 0..128, ..]);
        let slice106_out1 = unsqueeze52_out1.slice(s![.., 128..256, ..]);
        let slice107_out1 = unsqueeze53_out1.clone().slice(s![.., 0..128, ..]);
        let slice108_out1 = unsqueeze53_out1.slice(s![.., 128..256, ..]);
        let slice109_out1 = unsqueeze54_out1.clone().slice(s![.., 0..128, ..]);
        let slice110_out1 = unsqueeze54_out1.slice(s![.., 128..256, ..]);
        let slice111_out1 = unsqueeze55_out1.clone().slice(s![.., 0..128, ..]);
        let slice112_out1 = unsqueeze55_out1.slice(s![.., 128..256, ..]);
        let slice113_out1 = unsqueeze56_out1.clone().slice(s![.., 0..128, ..]);
        let slice114_out1 = unsqueeze56_out1.slice(s![.., 128..256, ..]);
        let slice115_out1 = unsqueeze57_out1.clone().slice(s![.., 0..128, ..]);
        let slice116_out1 = unsqueeze57_out1.slice(s![.., 128..256, ..]);
        let slice117_out1 = unsqueeze58_out1.clone().slice(s![.., 0..128, ..]);
        let slice118_out1 = unsqueeze58_out1.slice(s![.., 128..256, ..]);
        let slice119_out1 = unsqueeze59_out1.clone().slice(s![.., 0..128, ..]);
        let slice120_out1 = unsqueeze59_out1.slice(s![.., 128..256, ..]);
        let slice121_out1 = unsqueeze60_out1.clone().slice(s![.., 0..128, ..]);
        let slice122_out1 = unsqueeze60_out1.slice(s![.., 128..256, ..]);
        let slice123_out1 = unsqueeze61_out1.clone().slice(s![.., 0..128, ..]);
        let slice124_out1 = unsqueeze61_out1.slice(s![.., 128..256, ..]);
        let slice125_out1 = unsqueeze62_out1.clone().slice(s![.., 0..128, ..]);
        let slice126_out1 = unsqueeze62_out1.slice(s![.., 128..256, ..]);
        let slice127_out1 = unsqueeze63_out1.clone().slice(s![.., 0..128, ..]);
        let slice128_out1 = unsqueeze63_out1.slice(s![.., 128..256, ..]);
        let slice129_out1 = unsqueeze64_out1.clone().slice(s![.., 0..128, ..]);
        let slice130_out1 = unsqueeze64_out1.slice(s![.., 128..256, ..]);
        let slice131_out1 = unsqueeze65_out1.clone().slice(s![.., 0..128, ..]);
        let slice132_out1 = unsqueeze65_out1.slice(s![.., 128..256, ..]);
        let slice133_out1 = unsqueeze66_out1.clone().slice(s![.., 0..128, ..]);
        let slice134_out1 = unsqueeze66_out1.slice(s![.., 128..256, ..]);
        let slice135_out1 = unsqueeze67_out1.clone().slice(s![.., 0..128, ..]);
        let slice136_out1 = unsqueeze67_out1.slice(s![.., 128..256, ..]);
        let slice137_out1 = unsqueeze68_out1.clone().slice(s![.., 0..128, ..]);
        let slice138_out1 = unsqueeze68_out1.slice(s![.., 128..256, ..]);
        let slice139_out1 = unsqueeze69_out1.clone().slice(s![.., 0..128, ..]);
        let slice140_out1 = unsqueeze69_out1.slice(s![.., 128..256, ..]);
        let slice141_out1 = unsqueeze70_out1.clone().slice(s![.., 0..128, ..]);
        let slice142_out1 = unsqueeze70_out1.slice(s![.., 128..256, ..]);
        let slice143_out1 = unsqueeze71_out1.clone().slice(s![.., 0..128, ..]);
        let slice144_out1 = unsqueeze71_out1.slice(s![.., 128..256, ..]);
        let slice145_out1 = unsqueeze72_out1.clone().slice(s![.., 0..128, ..]);
        let slice146_out1 = unsqueeze72_out1.slice(s![.., 128..256, ..]);
        let slice147_out1 = unsqueeze73_out1.clone().slice(s![.., 0..128, ..]);
        let slice148_out1 = unsqueeze73_out1.slice(s![.., 128..256, ..]);
        let slice149_out1 = unsqueeze74_out1.clone().slice(s![.., 0..128, ..]);
        let slice150_out1 = unsqueeze74_out1.slice(s![.., 128..256, ..]);
        let constantofshape1_out1 = Tensor::<
            1,
        >::from_data(
                burn::tensor::TensorData::from([1f32 as f64]),
                (self.device(), burn::tensor::DType::F32),
            )
            .reshape([1, 1])
            .expand(concat1_out1);
        let constant168_out1 = self.constant168.val();
        let gather4_out1 = {
            let axis_size = constant168_out1.dims()[0] as i64;
            let negative = slice4_out1.clone().lower_elem(0i64);
            let corrected = slice4_out1.clone() + axis_size;
            let indices = slice4_out1.mask_where(negative, corrected);
            constant168_out1.take::<2, 3>(0, indices)
        };
        let layernormalization1_out1 = {
            let dtype = transpose2_out1.dtype();
            self.layernormalization1
                .forward(transpose2_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let transpose3_out1 = slice5_out1.permute([0, 2, 1]);
        let transpose4_out1 = slice6_out1.permute([0, 2, 1]);
        let transpose5_out1 = slice7_out1.permute([0, 2, 1]);
        let transpose6_out1 = slice8_out1.permute([0, 2, 1]);
        let transpose7_out1 = slice9_out1.permute([0, 2, 1]);
        let transpose8_out1 = slice10_out1.permute([0, 2, 1]);
        let constant171_out1 = self.constant171.val();
        let add1_out1 = slice11_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add2_out1 = slice13_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add3_out1 = slice15_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add4_out1 = slice17_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add5_out1 = slice19_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add6_out1 = slice21_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add7_out1 = slice23_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add8_out1 = slice25_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add9_out1 = slice27_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add10_out1 = slice29_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add11_out1 = slice31_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add12_out1 = slice33_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add13_out1 = slice35_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add14_out1 = slice37_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add15_out1 = slice39_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add16_out1 = slice41_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add17_out1 = slice43_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add18_out1 = slice45_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add19_out1 = slice47_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add20_out1 = slice49_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add21_out1 = slice51_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add22_out1 = slice53_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add23_out1 = slice55_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add24_out1 = slice57_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add25_out1 = slice59_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add26_out1 = slice61_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add27_out1 = slice63_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add28_out1 = slice65_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add29_out1 = slice67_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add30_out1 = slice69_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add31_out1 = slice71_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add32_out1 = slice73_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add33_out1 = slice75_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add34_out1 = slice77_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add35_out1 = slice79_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add36_out1 = slice81_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add37_out1 = slice83_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add38_out1 = slice85_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add39_out1 = slice87_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add40_out1 = slice89_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add41_out1 = slice91_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add42_out1 = slice93_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add43_out1 = slice95_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add44_out1 = slice97_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add45_out1 = slice99_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add46_out1 = slice101_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add47_out1 = slice103_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add48_out1 = slice105_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add49_out1 = slice107_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add50_out1 = slice109_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add51_out1 = slice111_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add52_out1 = slice113_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add53_out1 = slice115_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add54_out1 = slice117_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add55_out1 = slice119_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add56_out1 = slice121_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add57_out1 = slice123_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add58_out1 = slice125_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add59_out1 = slice127_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add60_out1 = slice129_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add61_out1 = slice131_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add62_out1 = slice133_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add63_out1 = slice135_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add64_out1 = slice137_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add65_out1 = slice139_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add66_out1 = slice141_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add67_out1 = slice143_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add68_out1 = slice145_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add69_out1 = slice147_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add70_out1 = slice149_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant172_out1 = self.constant172.val();
        let equal1_out1 = Tensor::<
            1,
            burn::tensor::Int,
        >::from_data(
                burn::tensor::TensorData::from(&concat1_out1 as &[i64]),
                (self.device(), burn::tensor::DType::I64),
            )
            .equal(constant172_out1.clone());
        let shape2_out1: [i64; 2] = {
            let axes = &constantofshape1_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let transpose9_out1 = layernormalization1_out1.permute([0, 2, 1]);
        let add71_out1 = transpose3_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add72_out1 = transpose5_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add73_out1 = transpose7_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let unsqueeze75_out1: Tensor<4> = constantofshape1_out1
            .unsqueeze_dims::<4>(&[1, 2]);
        let constant174_out1 = self.constant174.val();
        let where1_out1 = Tensor::<
            1,
            burn::tensor::Int,
        >::from_data(
                burn::tensor::TensorData::from(&concat1_out1 as &[i64]),
                (self.device(), burn::tensor::DType::I64),
            )
            .mask_where(equal1_out1, constant174_out1.clone());
        let gather5_out1 = shape2_out1[0] as i64;
        let gather6_out1 = shape2_out1[1] as i64;
        let leakyrelu1_out1 = burn::tensor::activation::leaky_relu(
            transpose9_out1,
            0.20000000298023224,
        );
        let expand1_out1 = {
            let onnx_shape: [i64; 2usize] = TryInto::<
                [i64; 2usize],
            >::try_into(where1_out1.to_data().convert::<i64>().as_slice().unwrap())
                .unwrap();
            let input_dims = slice3_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..2usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            slice3_out1.expand(shape)
        };
        let unsqueeze76_out1 = [gather5_out1 as i64];
        let unsqueeze77_out1 = [gather6_out1 as i64];
        let conv1d2_out1 = self.conv1d2.forward(leakyrelu1_out1);
        let constant178_out1 = self.constant178.val();
        let gather7_out1 = {
            let axis_size = constant178_out1.dims()[0] as i64;
            let negative = expand1_out1.clone().lower_elem(0i64);
            let corrected = expand1_out1.clone() + axis_size;
            let indices = expand1_out1.mask_where(negative, corrected);
            constant178_out1.take::<2, 3>(0, indices)
        };
        let concat2_out1: [i64; 4usize] = [
            &unsqueeze76_out1[..],
            &constant157_out1[..],
            &unsqueeze1_out1[..],
            &unsqueeze77_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let transpose10_out1 = conv1d2_out1.permute([0, 2, 1]);
        let add74_out1 = gather1_out1.add(gather7_out1);
        let layernormalization2_out1 = {
            let dtype = transpose10_out1.dtype();
            self.layernormalization2
                .forward(transpose10_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let add75_out1 = add74_out1.add(gather4_out1);
        let constant181_out1 = self.constant181.val();
        let equal2_out1 = Tensor::<
            1,
            burn::tensor::Int,
        >::from_data(
                burn::tensor::TensorData::from(&concat2_out1 as &[i64]),
                (self.device(), burn::tensor::DType::I64),
            )
            .equal(constant181_out1);
        let transpose11_out1 = layernormalization2_out1.permute([0, 2, 1]);
        let layernormalization3_out1 = {
            let dtype = add75_out1.dtype();
            self.layernormalization3
                .forward(add75_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let constant184_out1 = self.constant184.val();
        let where2_out1 = Tensor::<
            1,
            burn::tensor::Int,
        >::from_data(
                burn::tensor::TensorData::from(&concat2_out1 as &[i64]),
                (self.device(), burn::tensor::DType::I64),
            )
            .mask_where(equal2_out1, constant184_out1);
        let leakyrelu2_out1 = burn::tensor::activation::leaky_relu(
            transpose11_out1,
            0.20000000298023224,
        );
        let expand2_out1 = {
            let onnx_shape: [i64; 4usize] = TryInto::<
                [i64; 4usize],
            >::try_into(where2_out1.to_data().convert::<i64>().as_slice().unwrap())
                .unwrap();
            let input_dims = unsqueeze75_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..4usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            unsqueeze75_out1.expand(shape)
        };
        let linear74_out1 = self.linear74.forward(layernormalization3_out1);
        let conv1d3_out1 = self.conv1d3.forward(leakyrelu2_out1);
        let constant188_out1 = self.constant188.val();
        let add76_out1 = (constant188_out1)
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear74_out1);
        let constant189_out1 = self.constant189.val();
        let sub1_out1 = (constant189_out1)
            .unsqueeze_dims(&[0isize, 1isize, 2isize])
            .sub(expand2_out1);
        let transpose12_out1 = conv1d3_out1.permute([0, 2, 1]);
        let shape3_out1: [i64; 3] = {
            let axes = &add76_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let linear75_out1 = self.linear75.forward(add76_out1.clone());
        let linear76_out1 = self.linear76.forward(add76_out1.clone());
        let linear77_out1 = self.linear77.forward(add76_out1.clone());
        let cast1_out1 = sub1_out1.clone().bool();
        let layernormalization4_out1 = {
            let dtype = transpose12_out1.dtype();
            self.layernormalization4
                .forward(transpose12_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let gather8_out1 = shape3_out1[0] as i64;
        let gather9_out1 = shape3_out1[1] as i64;
        let constant195_out1 = self.constant195.val();
        let add77_out1 = (constant195_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear75_out1);
        let constant196_out1 = self.constant196.val();
        let add78_out1 = (constant196_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear76_out1);
        let constant197_out1 = self.constant197.val();
        let add79_out1 = (constant197_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear77_out1);
        let constant198_out1 = -340282350000000000000000000000000000000f32;
        let where3_out1 = sub1_out1.mask_fill(cast1_out1, constant198_out1);
        let transpose13_out1 = layernormalization4_out1.permute([0, 2, 1]);
        let shape4_out1: [i64; 3] = {
            let axes = &add77_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape5_out1: [i64; 3] = {
            let axes = &add78_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape6_out1: [i64; 3] = {
            let axes = &add79_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze78_out1 = [gather8_out1 as i64];
        let unsqueeze79_out1 = [gather9_out1 as i64];
        let leakyrelu3_out1 = burn::tensor::activation::leaky_relu(
            transpose13_out1,
            0.20000000298023224,
        );
        let gather10_out1 = shape4_out1[0] as i64;
        let gather11_out1 = shape4_out1[1] as i64;
        let gather12_out1 = shape5_out1[0] as i64;
        let gather13_out1 = shape5_out1[1] as i64;
        let gather14_out1 = shape6_out1[0] as i64;
        let gather15_out1 = shape6_out1[1] as i64;
        let constant199_out1: [i64; 1] = [768i64];
        let concat3_out1: [i64; 3usize] = [
            &unsqueeze78_out1[..],
            &unsqueeze79_out1[..],
            &constant199_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let transpose14_out1 = leakyrelu3_out1.permute([2, 0, 1]);
        let unsqueeze80_out1 = [gather10_out1 as i64];
        let unsqueeze81_out1 = [gather11_out1 as i64];
        let unsqueeze82_out1 = [gather12_out1 as i64];
        let unsqueeze83_out1 = [gather13_out1 as i64];
        let unsqueeze84_out1 = [gather14_out1 as i64];
        let unsqueeze85_out1 = [gather15_out1 as i64];
        let constant203_out1 = self.constant203.val();
        let (lstm1_out1, lstm1_out2, lstm1_out3) = {
            let (output_seq, final_state) = self
                .lstm1
                .forward(
                    transpose14_out1,
                    Some(LstmState::new(constant203_out1.clone(), constant203_out1)),
                );
            (
                {
                    let [seq_len, batch_size, _] = output_seq.dims();
                    let reshaped = output_seq
                        .reshape([seq_len, batch_size, 2, 256usize]);
                    reshaped.swap_dims(1, 2)
                },
                final_state.hidden,
                final_state.cell,
            )
        };
        let constant204_out1: [i64; 1] = [12i64];
        let constant205_out1: [i64; 1] = [64i64];
        let concat4_out1: [i64; 4usize] = [
            &unsqueeze80_out1[..],
            &unsqueeze81_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat5_out1: [i64; 4usize] = [
            &unsqueeze82_out1[..],
            &unsqueeze83_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat6_out1: [i64; 4usize] = [
            &unsqueeze84_out1[..],
            &unsqueeze85_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let transpose15_out1 = lstm1_out1.permute([0, 2, 1, 3]);
        let reshape1_out1 = add77_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat4_out1));
        let reshape2_out1 = add78_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat5_out1));
        let reshape3_out1 = add79_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat6_out1));
        let reshape4_out1 = transpose15_out1
            .reshape(burn::tensor::ZeroDimPlaceholders([0, 0, -1]));
        let transpose16_out1 = reshape1_out1.permute([0, 2, 1, 3]);
        let transpose17_out1 = reshape3_out1.permute([0, 2, 1, 3]);
        let transpose18_out1 = reshape2_out1.permute([0, 2, 3, 1]);
        let transpose19_out1 = reshape4_out1.permute([1, 2, 0]);
        let matmul5_k_corrected = transpose18_out1.permute([0, 1, 3, 2]);
        let (matmul6_out1,) = {
            let q = transpose16_out1;
            let k = matmul5_k_corrected;
            let v = transpose17_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1.clone();
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul6_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                None,
                burn::tensor::ops::AttentionModuleOptions {
                    scale: None,
                    softcap: None,
                    is_causal: false,
                    ..Default::default()
                },
            );
            let matmul6_out1 = {
                let dims = matmul6_out1.dims();
                matmul6_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul6_out1,)
        };
        let transpose20_out1 = matmul6_out1.permute([0, 2, 1, 3]);
        let reshape5_out1 = transpose20_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat3_out1));
        let linear78_out1 = self.linear78.forward(reshape5_out1);
        let add81_out1 = add76_out1.add(linear78_out1);
        let layernormalization5_out1 = {
            let dtype = add81_out1.dtype();
            self.layernormalization5
                .forward(add81_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear79_out1 = self.linear79.forward(layernormalization5_out1.clone());
        let constant215_out1 = self.constant215.val();
        let mul3_out1 = linear79_out1
            .clone()
            .mul((constant215_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant216_out1 = self.constant216.val();
        let pow1_out1 = linear79_out1
            .clone()
            .powf((constant216_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant217_out1 = self.constant217.val();
        let mul4_out1 = pow1_out1
            .mul((constant217_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add82_out1 = linear79_out1.add(mul4_out1);
        let constant218_out1 = self.constant218.val();
        let mul5_out1 = add82_out1
            .mul((constant218_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let tanh1_out1 = mul5_out1.tanh();
        let add83_out1 = tanh1_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul6_out1 = mul3_out1.mul(add83_out1);
        let linear80_out1 = self.linear80.forward(mul6_out1);
        let add84_out1 = linear80_out1.add(layernormalization5_out1);
        let layernormalization6_out1 = {
            let dtype = add84_out1.dtype();
            self.layernormalization6
                .forward(add84_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let shape8_out1: [i64; 3] = {
            let axes = &layernormalization6_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let linear81_out1 = self.linear81.forward(layernormalization6_out1.clone());
        let linear82_out1 = self.linear82.forward(layernormalization6_out1.clone());
        let linear83_out1 = self.linear83.forward(layernormalization6_out1.clone());
        let gather16_out1 = shape8_out1[0] as i64;
        let gather17_out1 = shape8_out1[1] as i64;
        let add85_out1 = (constant195_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear81_out1);
        let add86_out1 = (constant196_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear82_out1);
        let add87_out1 = (constant197_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear83_out1);
        let shape9_out1: [i64; 3] = {
            let axes = &add85_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape10_out1: [i64; 3] = {
            let axes = &add86_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape11_out1: [i64; 3] = {
            let axes = &add87_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze86_out1 = [gather16_out1 as i64];
        let unsqueeze87_out1 = [gather17_out1 as i64];
        let gather18_out1 = shape9_out1[0] as i64;
        let gather19_out1 = shape9_out1[1] as i64;
        let gather20_out1 = shape10_out1[0] as i64;
        let gather21_out1 = shape10_out1[1] as i64;
        let gather22_out1 = shape11_out1[0] as i64;
        let gather23_out1 = shape11_out1[1] as i64;
        let concat7_out1: [i64; 3usize] = [
            &unsqueeze86_out1[..],
            &unsqueeze87_out1[..],
            &constant199_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let unsqueeze88_out1 = [gather18_out1 as i64];
        let unsqueeze89_out1 = [gather19_out1 as i64];
        let unsqueeze90_out1 = [gather20_out1 as i64];
        let unsqueeze91_out1 = [gather21_out1 as i64];
        let unsqueeze92_out1 = [gather22_out1 as i64];
        let unsqueeze93_out1 = [gather23_out1 as i64];
        let concat8_out1: [i64; 4usize] = [
            &unsqueeze88_out1[..],
            &unsqueeze89_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat9_out1: [i64; 4usize] = [
            &unsqueeze90_out1[..],
            &unsqueeze91_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat10_out1: [i64; 4usize] = [
            &unsqueeze92_out1[..],
            &unsqueeze93_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape6_out1 = add85_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat8_out1));
        let reshape7_out1 = add86_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat9_out1));
        let reshape8_out1 = add87_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat10_out1));
        let transpose21_out1 = reshape6_out1.permute([0, 2, 1, 3]);
        let transpose22_out1 = reshape8_out1.permute([0, 2, 1, 3]);
        let transpose23_out1 = reshape7_out1.permute([0, 2, 3, 1]);
        let matmul13_k_corrected = transpose23_out1.permute([0, 1, 3, 2]);
        let (matmul14_out1,) = {
            let q = transpose21_out1;
            let k = matmul13_k_corrected;
            let v = transpose22_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1.clone();
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul14_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                None,
                burn::tensor::ops::AttentionModuleOptions {
                    scale: None,
                    softcap: None,
                    is_causal: false,
                    ..Default::default()
                },
            );
            let matmul14_out1 = {
                let dims = matmul14_out1.dims();
                matmul14_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul14_out1,)
        };
        let transpose24_out1 = matmul14_out1.permute([0, 2, 1, 3]);
        let reshape9_out1 = transpose24_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat7_out1));
        let linear84_out1 = self.linear84.forward(reshape9_out1);
        let add89_out1 = layernormalization6_out1.add(linear84_out1);
        let layernormalization7_out1 = {
            let dtype = add89_out1.dtype();
            self.layernormalization7
                .forward(add89_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear85_out1 = self.linear85.forward(layernormalization7_out1.clone());
        let mul9_out1 = linear85_out1
            .clone()
            .mul((constant215_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow2_out1 = linear85_out1
            .clone()
            .powf((constant216_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul10_out1 = pow2_out1
            .mul((constant217_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add90_out1 = linear85_out1.add(mul10_out1);
        let mul11_out1 = add90_out1
            .mul((constant218_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let tanh2_out1 = mul11_out1.tanh();
        let add91_out1 = tanh2_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul12_out1 = mul9_out1.mul(add91_out1);
        let linear86_out1 = self.linear86.forward(mul12_out1);
        let add92_out1 = linear86_out1.add(layernormalization7_out1);
        let layernormalization8_out1 = {
            let dtype = add92_out1.dtype();
            self.layernormalization8
                .forward(add92_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let shape13_out1: [i64; 3] = {
            let axes = &layernormalization8_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let linear87_out1 = self.linear87.forward(layernormalization8_out1.clone());
        let linear88_out1 = self.linear88.forward(layernormalization8_out1.clone());
        let linear89_out1 = self.linear89.forward(layernormalization8_out1.clone());
        let gather24_out1 = shape13_out1[0] as i64;
        let gather25_out1 = shape13_out1[1] as i64;
        let add93_out1 = (constant195_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear87_out1);
        let add94_out1 = (constant196_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear88_out1);
        let add95_out1 = (constant197_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear89_out1);
        let shape14_out1: [i64; 3] = {
            let axes = &add93_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape15_out1: [i64; 3] = {
            let axes = &add94_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape16_out1: [i64; 3] = {
            let axes = &add95_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze94_out1 = [gather24_out1 as i64];
        let unsqueeze95_out1 = [gather25_out1 as i64];
        let gather26_out1 = shape14_out1[0] as i64;
        let gather27_out1 = shape14_out1[1] as i64;
        let gather28_out1 = shape15_out1[0] as i64;
        let gather29_out1 = shape15_out1[1] as i64;
        let gather30_out1 = shape16_out1[0] as i64;
        let gather31_out1 = shape16_out1[1] as i64;
        let concat11_out1: [i64; 3usize] = [
            &unsqueeze94_out1[..],
            &unsqueeze95_out1[..],
            &constant199_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let unsqueeze96_out1 = [gather26_out1 as i64];
        let unsqueeze97_out1 = [gather27_out1 as i64];
        let unsqueeze98_out1 = [gather28_out1 as i64];
        let unsqueeze99_out1 = [gather29_out1 as i64];
        let unsqueeze100_out1 = [gather30_out1 as i64];
        let unsqueeze101_out1 = [gather31_out1 as i64];
        let concat12_out1: [i64; 4usize] = [
            &unsqueeze96_out1[..],
            &unsqueeze97_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat13_out1: [i64; 4usize] = [
            &unsqueeze98_out1[..],
            &unsqueeze99_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat14_out1: [i64; 4usize] = [
            &unsqueeze100_out1[..],
            &unsqueeze101_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape10_out1 = add93_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat12_out1));
        let reshape11_out1 = add94_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat13_out1));
        let reshape12_out1 = add95_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat14_out1));
        let transpose25_out1 = reshape10_out1.permute([0, 2, 1, 3]);
        let transpose26_out1 = reshape12_out1.permute([0, 2, 1, 3]);
        let transpose27_out1 = reshape11_out1.permute([0, 2, 3, 1]);
        let matmul21_k_corrected = transpose27_out1.permute([0, 1, 3, 2]);
        let (matmul22_out1,) = {
            let q = transpose25_out1;
            let k = matmul21_k_corrected;
            let v = transpose26_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1.clone();
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul22_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                None,
                burn::tensor::ops::AttentionModuleOptions {
                    scale: None,
                    softcap: None,
                    is_causal: false,
                    ..Default::default()
                },
            );
            let matmul22_out1 = {
                let dims = matmul22_out1.dims();
                matmul22_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul22_out1,)
        };
        let transpose28_out1 = matmul22_out1.permute([0, 2, 1, 3]);
        let reshape13_out1 = transpose28_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat11_out1));
        let linear90_out1 = self.linear90.forward(reshape13_out1);
        let add97_out1 = layernormalization8_out1.add(linear90_out1);
        let layernormalization9_out1 = {
            let dtype = add97_out1.dtype();
            self.layernormalization9
                .forward(add97_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear91_out1 = self.linear91.forward(layernormalization9_out1.clone());
        let mul15_out1 = linear91_out1
            .clone()
            .mul((constant215_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow3_out1 = linear91_out1
            .clone()
            .powf((constant216_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul16_out1 = pow3_out1
            .mul((constant217_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add98_out1 = linear91_out1.add(mul16_out1);
        let mul17_out1 = add98_out1
            .mul((constant218_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let tanh3_out1 = mul17_out1.tanh();
        let add99_out1 = tanh3_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul18_out1 = mul15_out1.mul(add99_out1);
        let linear92_out1 = self.linear92.forward(mul18_out1);
        let add100_out1 = linear92_out1.add(layernormalization9_out1);
        let layernormalization10_out1 = {
            let dtype = add100_out1.dtype();
            self.layernormalization10
                .forward(add100_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let shape18_out1: [i64; 3] = {
            let axes = &layernormalization10_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let linear93_out1 = self.linear93.forward(layernormalization10_out1.clone());
        let linear94_out1 = self.linear94.forward(layernormalization10_out1.clone());
        let linear95_out1 = self.linear95.forward(layernormalization10_out1.clone());
        let gather32_out1 = shape18_out1[0] as i64;
        let gather33_out1 = shape18_out1[1] as i64;
        let add101_out1 = (constant195_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear93_out1);
        let add102_out1 = (constant196_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear94_out1);
        let add103_out1 = (constant197_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear95_out1);
        let shape19_out1: [i64; 3] = {
            let axes = &add101_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape20_out1: [i64; 3] = {
            let axes = &add102_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape21_out1: [i64; 3] = {
            let axes = &add103_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze102_out1 = [gather32_out1 as i64];
        let unsqueeze103_out1 = [gather33_out1 as i64];
        let gather34_out1 = shape19_out1[0] as i64;
        let gather35_out1 = shape19_out1[1] as i64;
        let gather36_out1 = shape20_out1[0] as i64;
        let gather37_out1 = shape20_out1[1] as i64;
        let gather38_out1 = shape21_out1[0] as i64;
        let gather39_out1 = shape21_out1[1] as i64;
        let concat15_out1: [i64; 3usize] = [
            &unsqueeze102_out1[..],
            &unsqueeze103_out1[..],
            &constant199_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let unsqueeze104_out1 = [gather34_out1 as i64];
        let unsqueeze105_out1 = [gather35_out1 as i64];
        let unsqueeze106_out1 = [gather36_out1 as i64];
        let unsqueeze107_out1 = [gather37_out1 as i64];
        let unsqueeze108_out1 = [gather38_out1 as i64];
        let unsqueeze109_out1 = [gather39_out1 as i64];
        let concat16_out1: [i64; 4usize] = [
            &unsqueeze104_out1[..],
            &unsqueeze105_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat17_out1: [i64; 4usize] = [
            &unsqueeze106_out1[..],
            &unsqueeze107_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat18_out1: [i64; 4usize] = [
            &unsqueeze108_out1[..],
            &unsqueeze109_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape14_out1 = add101_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat16_out1));
        let reshape15_out1 = add102_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat17_out1));
        let reshape16_out1 = add103_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat18_out1));
        let transpose29_out1 = reshape14_out1.permute([0, 2, 1, 3]);
        let transpose30_out1 = reshape16_out1.permute([0, 2, 1, 3]);
        let transpose31_out1 = reshape15_out1.permute([0, 2, 3, 1]);
        let matmul29_k_corrected = transpose31_out1.permute([0, 1, 3, 2]);
        let (matmul30_out1,) = {
            let q = transpose29_out1;
            let k = matmul29_k_corrected;
            let v = transpose30_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1.clone();
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul30_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                None,
                burn::tensor::ops::AttentionModuleOptions {
                    scale: None,
                    softcap: None,
                    is_causal: false,
                    ..Default::default()
                },
            );
            let matmul30_out1 = {
                let dims = matmul30_out1.dims();
                matmul30_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul30_out1,)
        };
        let transpose32_out1 = matmul30_out1.permute([0, 2, 1, 3]);
        let reshape17_out1 = transpose32_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat15_out1));
        let linear96_out1 = self.linear96.forward(reshape17_out1);
        let add105_out1 = layernormalization10_out1.add(linear96_out1);
        let layernormalization11_out1 = {
            let dtype = add105_out1.dtype();
            self.layernormalization11
                .forward(add105_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear97_out1 = self.linear97.forward(layernormalization11_out1.clone());
        let mul21_out1 = linear97_out1
            .clone()
            .mul((constant215_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow4_out1 = linear97_out1
            .clone()
            .powf((constant216_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul22_out1 = pow4_out1
            .mul((constant217_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add106_out1 = linear97_out1.add(mul22_out1);
        let mul23_out1 = add106_out1
            .mul((constant218_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let tanh4_out1 = mul23_out1.tanh();
        let add107_out1 = tanh4_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul24_out1 = mul21_out1.mul(add107_out1);
        let linear98_out1 = self.linear98.forward(mul24_out1);
        let add108_out1 = linear98_out1.add(layernormalization11_out1);
        let layernormalization12_out1 = {
            let dtype = add108_out1.dtype();
            self.layernormalization12
                .forward(add108_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let shape23_out1: [i64; 3] = {
            let axes = &layernormalization12_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let linear99_out1 = self.linear99.forward(layernormalization12_out1.clone());
        let linear100_out1 = self.linear100.forward(layernormalization12_out1.clone());
        let linear101_out1 = self.linear101.forward(layernormalization12_out1.clone());
        let gather40_out1 = shape23_out1[0] as i64;
        let gather41_out1 = shape23_out1[1] as i64;
        let add109_out1 = (constant195_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear99_out1);
        let add110_out1 = (constant196_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear100_out1);
        let add111_out1 = (constant197_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear101_out1);
        let shape24_out1: [i64; 3] = {
            let axes = &add109_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape25_out1: [i64; 3] = {
            let axes = &add110_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape26_out1: [i64; 3] = {
            let axes = &add111_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze110_out1 = [gather40_out1 as i64];
        let unsqueeze111_out1 = [gather41_out1 as i64];
        let gather42_out1 = shape24_out1[0] as i64;
        let gather43_out1 = shape24_out1[1] as i64;
        let gather44_out1 = shape25_out1[0] as i64;
        let gather45_out1 = shape25_out1[1] as i64;
        let gather46_out1 = shape26_out1[0] as i64;
        let gather47_out1 = shape26_out1[1] as i64;
        let concat19_out1: [i64; 3usize] = [
            &unsqueeze110_out1[..],
            &unsqueeze111_out1[..],
            &constant199_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let unsqueeze112_out1 = [gather42_out1 as i64];
        let unsqueeze113_out1 = [gather43_out1 as i64];
        let unsqueeze114_out1 = [gather44_out1 as i64];
        let unsqueeze115_out1 = [gather45_out1 as i64];
        let unsqueeze116_out1 = [gather46_out1 as i64];
        let unsqueeze117_out1 = [gather47_out1 as i64];
        let concat20_out1: [i64; 4usize] = [
            &unsqueeze112_out1[..],
            &unsqueeze113_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat21_out1: [i64; 4usize] = [
            &unsqueeze114_out1[..],
            &unsqueeze115_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat22_out1: [i64; 4usize] = [
            &unsqueeze116_out1[..],
            &unsqueeze117_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape18_out1 = add109_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat20_out1));
        let reshape19_out1 = add110_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat21_out1));
        let reshape20_out1 = add111_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat22_out1));
        let transpose33_out1 = reshape18_out1.permute([0, 2, 1, 3]);
        let transpose34_out1 = reshape20_out1.permute([0, 2, 1, 3]);
        let transpose35_out1 = reshape19_out1.permute([0, 2, 3, 1]);
        let matmul37_k_corrected = transpose35_out1.permute([0, 1, 3, 2]);
        let (matmul38_out1,) = {
            let q = transpose33_out1;
            let k = matmul37_k_corrected;
            let v = transpose34_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1.clone();
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul38_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                None,
                burn::tensor::ops::AttentionModuleOptions {
                    scale: None,
                    softcap: None,
                    is_causal: false,
                    ..Default::default()
                },
            );
            let matmul38_out1 = {
                let dims = matmul38_out1.dims();
                matmul38_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul38_out1,)
        };
        let transpose36_out1 = matmul38_out1.permute([0, 2, 1, 3]);
        let reshape21_out1 = transpose36_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat19_out1));
        let linear102_out1 = self.linear102.forward(reshape21_out1);
        let add113_out1 = layernormalization12_out1.add(linear102_out1);
        let layernormalization13_out1 = {
            let dtype = add113_out1.dtype();
            self.layernormalization13
                .forward(add113_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear103_out1 = self.linear103.forward(layernormalization13_out1.clone());
        let mul27_out1 = linear103_out1
            .clone()
            .mul((constant215_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow5_out1 = linear103_out1
            .clone()
            .powf((constant216_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul28_out1 = pow5_out1
            .mul((constant217_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add114_out1 = linear103_out1.add(mul28_out1);
        let mul29_out1 = add114_out1
            .mul((constant218_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let tanh5_out1 = mul29_out1.tanh();
        let add115_out1 = tanh5_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul30_out1 = mul27_out1.mul(add115_out1);
        let linear104_out1 = self.linear104.forward(mul30_out1);
        let add116_out1 = linear104_out1.add(layernormalization13_out1);
        let layernormalization14_out1 = {
            let dtype = add116_out1.dtype();
            self.layernormalization14
                .forward(add116_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let shape28_out1: [i64; 3] = {
            let axes = &layernormalization14_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let linear105_out1 = self.linear105.forward(layernormalization14_out1.clone());
        let linear106_out1 = self.linear106.forward(layernormalization14_out1.clone());
        let linear107_out1 = self.linear107.forward(layernormalization14_out1.clone());
        let gather48_out1 = shape28_out1[0] as i64;
        let gather49_out1 = shape28_out1[1] as i64;
        let add117_out1 = (constant195_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear105_out1);
        let add118_out1 = (constant196_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear106_out1);
        let add119_out1 = (constant197_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear107_out1);
        let shape29_out1: [i64; 3] = {
            let axes = &add117_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape30_out1: [i64; 3] = {
            let axes = &add118_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape31_out1: [i64; 3] = {
            let axes = &add119_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze118_out1 = [gather48_out1 as i64];
        let unsqueeze119_out1 = [gather49_out1 as i64];
        let gather50_out1 = shape29_out1[0] as i64;
        let gather51_out1 = shape29_out1[1] as i64;
        let gather52_out1 = shape30_out1[0] as i64;
        let gather53_out1 = shape30_out1[1] as i64;
        let gather54_out1 = shape31_out1[0] as i64;
        let gather55_out1 = shape31_out1[1] as i64;
        let concat23_out1: [i64; 3usize] = [
            &unsqueeze118_out1[..],
            &unsqueeze119_out1[..],
            &constant199_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let unsqueeze120_out1 = [gather50_out1 as i64];
        let unsqueeze121_out1 = [gather51_out1 as i64];
        let unsqueeze122_out1 = [gather52_out1 as i64];
        let unsqueeze123_out1 = [gather53_out1 as i64];
        let unsqueeze124_out1 = [gather54_out1 as i64];
        let unsqueeze125_out1 = [gather55_out1 as i64];
        let concat24_out1: [i64; 4usize] = [
            &unsqueeze120_out1[..],
            &unsqueeze121_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat25_out1: [i64; 4usize] = [
            &unsqueeze122_out1[..],
            &unsqueeze123_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat26_out1: [i64; 4usize] = [
            &unsqueeze124_out1[..],
            &unsqueeze125_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape22_out1 = add117_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat24_out1));
        let reshape23_out1 = add118_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat25_out1));
        let reshape24_out1 = add119_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat26_out1));
        let transpose37_out1 = reshape22_out1.permute([0, 2, 1, 3]);
        let transpose38_out1 = reshape24_out1.permute([0, 2, 1, 3]);
        let transpose39_out1 = reshape23_out1.permute([0, 2, 3, 1]);
        let matmul45_k_corrected = transpose39_out1.permute([0, 1, 3, 2]);
        let (matmul46_out1,) = {
            let q = transpose37_out1;
            let k = matmul45_k_corrected;
            let v = transpose38_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1.clone();
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul46_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                None,
                burn::tensor::ops::AttentionModuleOptions {
                    scale: None,
                    softcap: None,
                    is_causal: false,
                    ..Default::default()
                },
            );
            let matmul46_out1 = {
                let dims = matmul46_out1.dims();
                matmul46_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul46_out1,)
        };
        let transpose40_out1 = matmul46_out1.permute([0, 2, 1, 3]);
        let reshape25_out1 = transpose40_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat23_out1));
        let linear108_out1 = self.linear108.forward(reshape25_out1);
        let add121_out1 = layernormalization14_out1.add(linear108_out1);
        let layernormalization15_out1 = {
            let dtype = add121_out1.dtype();
            self.layernormalization15
                .forward(add121_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear109_out1 = self.linear109.forward(layernormalization15_out1.clone());
        let mul33_out1 = linear109_out1
            .clone()
            .mul((constant215_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow6_out1 = linear109_out1
            .clone()
            .powf((constant216_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul34_out1 = pow6_out1
            .mul((constant217_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add122_out1 = linear109_out1.add(mul34_out1);
        let mul35_out1 = add122_out1
            .mul((constant218_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let tanh6_out1 = mul35_out1.tanh();
        let add123_out1 = tanh6_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul36_out1 = mul33_out1.mul(add123_out1);
        let linear110_out1 = self.linear110.forward(mul36_out1);
        let add124_out1 = linear110_out1.add(layernormalization15_out1);
        let layernormalization16_out1 = {
            let dtype = add124_out1.dtype();
            self.layernormalization16
                .forward(add124_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let shape33_out1: [i64; 3] = {
            let axes = &layernormalization16_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let linear111_out1 = self.linear111.forward(layernormalization16_out1.clone());
        let linear112_out1 = self.linear112.forward(layernormalization16_out1.clone());
        let linear113_out1 = self.linear113.forward(layernormalization16_out1.clone());
        let gather56_out1 = shape33_out1[0] as i64;
        let gather57_out1 = shape33_out1[1] as i64;
        let add125_out1 = (constant195_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear111_out1);
        let add126_out1 = (constant196_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear112_out1);
        let add127_out1 = (constant197_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear113_out1);
        let shape34_out1: [i64; 3] = {
            let axes = &add125_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape35_out1: [i64; 3] = {
            let axes = &add126_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape36_out1: [i64; 3] = {
            let axes = &add127_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze126_out1 = [gather56_out1 as i64];
        let unsqueeze127_out1 = [gather57_out1 as i64];
        let gather58_out1 = shape34_out1[0] as i64;
        let gather59_out1 = shape34_out1[1] as i64;
        let gather60_out1 = shape35_out1[0] as i64;
        let gather61_out1 = shape35_out1[1] as i64;
        let gather62_out1 = shape36_out1[0] as i64;
        let gather63_out1 = shape36_out1[1] as i64;
        let concat27_out1: [i64; 3usize] = [
            &unsqueeze126_out1[..],
            &unsqueeze127_out1[..],
            &constant199_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let unsqueeze128_out1 = [gather58_out1 as i64];
        let unsqueeze129_out1 = [gather59_out1 as i64];
        let unsqueeze130_out1 = [gather60_out1 as i64];
        let unsqueeze131_out1 = [gather61_out1 as i64];
        let unsqueeze132_out1 = [gather62_out1 as i64];
        let unsqueeze133_out1 = [gather63_out1 as i64];
        let concat28_out1: [i64; 4usize] = [
            &unsqueeze128_out1[..],
            &unsqueeze129_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat29_out1: [i64; 4usize] = [
            &unsqueeze130_out1[..],
            &unsqueeze131_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat30_out1: [i64; 4usize] = [
            &unsqueeze132_out1[..],
            &unsqueeze133_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape26_out1 = add125_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat28_out1));
        let reshape27_out1 = add126_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat29_out1));
        let reshape28_out1 = add127_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat30_out1));
        let transpose41_out1 = reshape26_out1.permute([0, 2, 1, 3]);
        let transpose42_out1 = reshape28_out1.permute([0, 2, 1, 3]);
        let transpose43_out1 = reshape27_out1.permute([0, 2, 3, 1]);
        let matmul53_k_corrected = transpose43_out1.permute([0, 1, 3, 2]);
        let (matmul54_out1,) = {
            let q = transpose41_out1;
            let k = matmul53_k_corrected;
            let v = transpose42_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1.clone();
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul54_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                None,
                burn::tensor::ops::AttentionModuleOptions {
                    scale: None,
                    softcap: None,
                    is_causal: false,
                    ..Default::default()
                },
            );
            let matmul54_out1 = {
                let dims = matmul54_out1.dims();
                matmul54_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul54_out1,)
        };
        let transpose44_out1 = matmul54_out1.permute([0, 2, 1, 3]);
        let reshape29_out1 = transpose44_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat27_out1));
        let linear114_out1 = self.linear114.forward(reshape29_out1);
        let add129_out1 = layernormalization16_out1.add(linear114_out1);
        let layernormalization17_out1 = {
            let dtype = add129_out1.dtype();
            self.layernormalization17
                .forward(add129_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear115_out1 = self.linear115.forward(layernormalization17_out1.clone());
        let mul39_out1 = linear115_out1
            .clone()
            .mul((constant215_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow7_out1 = linear115_out1
            .clone()
            .powf((constant216_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul40_out1 = pow7_out1
            .mul((constant217_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add130_out1 = linear115_out1.add(mul40_out1);
        let mul41_out1 = add130_out1
            .mul((constant218_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let tanh7_out1 = mul41_out1.tanh();
        let add131_out1 = tanh7_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul42_out1 = mul39_out1.mul(add131_out1);
        let linear116_out1 = self.linear116.forward(mul42_out1);
        let add132_out1 = linear116_out1.add(layernormalization17_out1);
        let layernormalization18_out1 = {
            let dtype = add132_out1.dtype();
            self.layernormalization18
                .forward(add132_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let shape38_out1: [i64; 3] = {
            let axes = &layernormalization18_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let linear117_out1 = self.linear117.forward(layernormalization18_out1.clone());
        let linear118_out1 = self.linear118.forward(layernormalization18_out1.clone());
        let linear119_out1 = self.linear119.forward(layernormalization18_out1.clone());
        let gather64_out1 = shape38_out1[0] as i64;
        let gather65_out1 = shape38_out1[1] as i64;
        let add133_out1 = (constant195_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear117_out1);
        let add134_out1 = (constant196_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear118_out1);
        let add135_out1 = (constant197_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear119_out1);
        let shape39_out1: [i64; 3] = {
            let axes = &add133_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape40_out1: [i64; 3] = {
            let axes = &add134_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape41_out1: [i64; 3] = {
            let axes = &add135_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze134_out1 = [gather64_out1 as i64];
        let unsqueeze135_out1 = [gather65_out1 as i64];
        let gather66_out1 = shape39_out1[0] as i64;
        let gather67_out1 = shape39_out1[1] as i64;
        let gather68_out1 = shape40_out1[0] as i64;
        let gather69_out1 = shape40_out1[1] as i64;
        let gather70_out1 = shape41_out1[0] as i64;
        let gather71_out1 = shape41_out1[1] as i64;
        let concat31_out1: [i64; 3usize] = [
            &unsqueeze134_out1[..],
            &unsqueeze135_out1[..],
            &constant199_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let unsqueeze136_out1 = [gather66_out1 as i64];
        let unsqueeze137_out1 = [gather67_out1 as i64];
        let unsqueeze138_out1 = [gather68_out1 as i64];
        let unsqueeze139_out1 = [gather69_out1 as i64];
        let unsqueeze140_out1 = [gather70_out1 as i64];
        let unsqueeze141_out1 = [gather71_out1 as i64];
        let concat32_out1: [i64; 4usize] = [
            &unsqueeze136_out1[..],
            &unsqueeze137_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat33_out1: [i64; 4usize] = [
            &unsqueeze138_out1[..],
            &unsqueeze139_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat34_out1: [i64; 4usize] = [
            &unsqueeze140_out1[..],
            &unsqueeze141_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape30_out1 = add133_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat32_out1));
        let reshape31_out1 = add134_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat33_out1));
        let reshape32_out1 = add135_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat34_out1));
        let transpose45_out1 = reshape30_out1.permute([0, 2, 1, 3]);
        let transpose46_out1 = reshape32_out1.permute([0, 2, 1, 3]);
        let transpose47_out1 = reshape31_out1.permute([0, 2, 3, 1]);
        let matmul61_k_corrected = transpose47_out1.permute([0, 1, 3, 2]);
        let (matmul62_out1,) = {
            let q = transpose45_out1;
            let k = matmul61_k_corrected;
            let v = transpose46_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1.clone();
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul62_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                None,
                burn::tensor::ops::AttentionModuleOptions {
                    scale: None,
                    softcap: None,
                    is_causal: false,
                    ..Default::default()
                },
            );
            let matmul62_out1 = {
                let dims = matmul62_out1.dims();
                matmul62_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul62_out1,)
        };
        let transpose48_out1 = matmul62_out1.permute([0, 2, 1, 3]);
        let reshape33_out1 = transpose48_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat31_out1));
        let linear120_out1 = self.linear120.forward(reshape33_out1);
        let add137_out1 = layernormalization18_out1.add(linear120_out1);
        let layernormalization19_out1 = {
            let dtype = add137_out1.dtype();
            self.layernormalization19
                .forward(add137_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear121_out1 = self.linear121.forward(layernormalization19_out1.clone());
        let mul45_out1 = linear121_out1
            .clone()
            .mul((constant215_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow8_out1 = linear121_out1
            .clone()
            .powf((constant216_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul46_out1 = pow8_out1
            .mul((constant217_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add138_out1 = linear121_out1.add(mul46_out1);
        let mul47_out1 = add138_out1
            .mul((constant218_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let tanh8_out1 = mul47_out1.tanh();
        let add139_out1 = tanh8_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul48_out1 = mul45_out1.mul(add139_out1);
        let linear122_out1 = self.linear122.forward(mul48_out1);
        let add140_out1 = linear122_out1.add(layernormalization19_out1);
        let layernormalization20_out1 = {
            let dtype = add140_out1.dtype();
            self.layernormalization20
                .forward(add140_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let shape43_out1: [i64; 3] = {
            let axes = &layernormalization20_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let linear123_out1 = self.linear123.forward(layernormalization20_out1.clone());
        let linear124_out1 = self.linear124.forward(layernormalization20_out1.clone());
        let linear125_out1 = self.linear125.forward(layernormalization20_out1.clone());
        let gather72_out1 = shape43_out1[0] as i64;
        let gather73_out1 = shape43_out1[1] as i64;
        let add141_out1 = (constant195_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear123_out1);
        let add142_out1 = (constant196_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear124_out1);
        let add143_out1 = (constant197_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear125_out1);
        let shape44_out1: [i64; 3] = {
            let axes = &add141_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape45_out1: [i64; 3] = {
            let axes = &add142_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape46_out1: [i64; 3] = {
            let axes = &add143_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze142_out1 = [gather72_out1 as i64];
        let unsqueeze143_out1 = [gather73_out1 as i64];
        let gather74_out1 = shape44_out1[0] as i64;
        let gather75_out1 = shape44_out1[1] as i64;
        let gather76_out1 = shape45_out1[0] as i64;
        let gather77_out1 = shape45_out1[1] as i64;
        let gather78_out1 = shape46_out1[0] as i64;
        let gather79_out1 = shape46_out1[1] as i64;
        let concat35_out1: [i64; 3usize] = [
            &unsqueeze142_out1[..],
            &unsqueeze143_out1[..],
            &constant199_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let unsqueeze144_out1 = [gather74_out1 as i64];
        let unsqueeze145_out1 = [gather75_out1 as i64];
        let unsqueeze146_out1 = [gather76_out1 as i64];
        let unsqueeze147_out1 = [gather77_out1 as i64];
        let unsqueeze148_out1 = [gather78_out1 as i64];
        let unsqueeze149_out1 = [gather79_out1 as i64];
        let concat36_out1: [i64; 4usize] = [
            &unsqueeze144_out1[..],
            &unsqueeze145_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat37_out1: [i64; 4usize] = [
            &unsqueeze146_out1[..],
            &unsqueeze147_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat38_out1: [i64; 4usize] = [
            &unsqueeze148_out1[..],
            &unsqueeze149_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape34_out1 = add141_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat36_out1));
        let reshape35_out1 = add142_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat37_out1));
        let reshape36_out1 = add143_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat38_out1));
        let transpose49_out1 = reshape34_out1.permute([0, 2, 1, 3]);
        let transpose50_out1 = reshape36_out1.permute([0, 2, 1, 3]);
        let transpose51_out1 = reshape35_out1.permute([0, 2, 3, 1]);
        let matmul69_k_corrected = transpose51_out1.permute([0, 1, 3, 2]);
        let (matmul70_out1,) = {
            let q = transpose49_out1;
            let k = matmul69_k_corrected;
            let v = transpose50_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1.clone();
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul70_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                None,
                burn::tensor::ops::AttentionModuleOptions {
                    scale: None,
                    softcap: None,
                    is_causal: false,
                    ..Default::default()
                },
            );
            let matmul70_out1 = {
                let dims = matmul70_out1.dims();
                matmul70_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul70_out1,)
        };
        let transpose52_out1 = matmul70_out1.permute([0, 2, 1, 3]);
        let reshape37_out1 = transpose52_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat35_out1));
        let linear126_out1 = self.linear126.forward(reshape37_out1);
        let add145_out1 = layernormalization20_out1.add(linear126_out1);
        let layernormalization21_out1 = {
            let dtype = add145_out1.dtype();
            self.layernormalization21
                .forward(add145_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear127_out1 = self.linear127.forward(layernormalization21_out1.clone());
        let mul51_out1 = linear127_out1
            .clone()
            .mul((constant215_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow9_out1 = linear127_out1
            .clone()
            .powf((constant216_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul52_out1 = pow9_out1
            .mul((constant217_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add146_out1 = linear127_out1.add(mul52_out1);
        let mul53_out1 = add146_out1
            .mul((constant218_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let tanh9_out1 = mul53_out1.tanh();
        let add147_out1 = tanh9_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul54_out1 = mul51_out1.mul(add147_out1);
        let linear128_out1 = self.linear128.forward(mul54_out1);
        let add148_out1 = linear128_out1.add(layernormalization21_out1);
        let layernormalization22_out1 = {
            let dtype = add148_out1.dtype();
            self.layernormalization22
                .forward(add148_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let shape48_out1: [i64; 3] = {
            let axes = &layernormalization22_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let linear129_out1 = self.linear129.forward(layernormalization22_out1.clone());
        let linear130_out1 = self.linear130.forward(layernormalization22_out1.clone());
        let linear131_out1 = self.linear131.forward(layernormalization22_out1.clone());
        let gather80_out1 = shape48_out1[0] as i64;
        let gather81_out1 = shape48_out1[1] as i64;
        let add149_out1 = (constant195_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear129_out1);
        let add150_out1 = (constant196_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear130_out1);
        let add151_out1 = (constant197_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear131_out1);
        let shape49_out1: [i64; 3] = {
            let axes = &add149_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape50_out1: [i64; 3] = {
            let axes = &add150_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape51_out1: [i64; 3] = {
            let axes = &add151_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze150_out1 = [gather80_out1 as i64];
        let unsqueeze151_out1 = [gather81_out1 as i64];
        let gather82_out1 = shape49_out1[0] as i64;
        let gather83_out1 = shape49_out1[1] as i64;
        let gather84_out1 = shape50_out1[0] as i64;
        let gather85_out1 = shape50_out1[1] as i64;
        let gather86_out1 = shape51_out1[0] as i64;
        let gather87_out1 = shape51_out1[1] as i64;
        let concat39_out1: [i64; 3usize] = [
            &unsqueeze150_out1[..],
            &unsqueeze151_out1[..],
            &constant199_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let unsqueeze152_out1 = [gather82_out1 as i64];
        let unsqueeze153_out1 = [gather83_out1 as i64];
        let unsqueeze154_out1 = [gather84_out1 as i64];
        let unsqueeze155_out1 = [gather85_out1 as i64];
        let unsqueeze156_out1 = [gather86_out1 as i64];
        let unsqueeze157_out1 = [gather87_out1 as i64];
        let concat40_out1: [i64; 4usize] = [
            &unsqueeze152_out1[..],
            &unsqueeze153_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat41_out1: [i64; 4usize] = [
            &unsqueeze154_out1[..],
            &unsqueeze155_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat42_out1: [i64; 4usize] = [
            &unsqueeze156_out1[..],
            &unsqueeze157_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape38_out1 = add149_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat40_out1));
        let reshape39_out1 = add150_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat41_out1));
        let reshape40_out1 = add151_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat42_out1));
        let transpose53_out1 = reshape38_out1.permute([0, 2, 1, 3]);
        let transpose54_out1 = reshape40_out1.permute([0, 2, 1, 3]);
        let transpose55_out1 = reshape39_out1.permute([0, 2, 3, 1]);
        let matmul77_k_corrected = transpose55_out1.permute([0, 1, 3, 2]);
        let (matmul78_out1,) = {
            let q = transpose53_out1;
            let k = matmul77_k_corrected;
            let v = transpose54_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1.clone();
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul78_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                None,
                burn::tensor::ops::AttentionModuleOptions {
                    scale: None,
                    softcap: None,
                    is_causal: false,
                    ..Default::default()
                },
            );
            let matmul78_out1 = {
                let dims = matmul78_out1.dims();
                matmul78_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul78_out1,)
        };
        let transpose56_out1 = matmul78_out1.permute([0, 2, 1, 3]);
        let reshape41_out1 = transpose56_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat39_out1));
        let linear132_out1 = self.linear132.forward(reshape41_out1);
        let add153_out1 = layernormalization22_out1.add(linear132_out1);
        let layernormalization23_out1 = {
            let dtype = add153_out1.dtype();
            self.layernormalization23
                .forward(add153_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear133_out1 = self.linear133.forward(layernormalization23_out1.clone());
        let mul57_out1 = linear133_out1
            .clone()
            .mul((constant215_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow10_out1 = linear133_out1
            .clone()
            .powf((constant216_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul58_out1 = pow10_out1
            .mul((constant217_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add154_out1 = linear133_out1.add(mul58_out1);
        let mul59_out1 = add154_out1
            .mul((constant218_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let tanh10_out1 = mul59_out1.tanh();
        let add155_out1 = tanh10_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul60_out1 = mul57_out1.mul(add155_out1);
        let linear134_out1 = self.linear134.forward(mul60_out1);
        let add156_out1 = linear134_out1.add(layernormalization23_out1);
        let layernormalization24_out1 = {
            let dtype = add156_out1.dtype();
            self.layernormalization24
                .forward(add156_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let shape53_out1: [i64; 3] = {
            let axes = &layernormalization24_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let linear135_out1 = self.linear135.forward(layernormalization24_out1.clone());
        let linear136_out1 = self.linear136.forward(layernormalization24_out1.clone());
        let linear137_out1 = self.linear137.forward(layernormalization24_out1.clone());
        let gather88_out1 = shape53_out1[0] as i64;
        let gather89_out1 = shape53_out1[1] as i64;
        let add157_out1 = (constant195_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear135_out1);
        let add158_out1 = (constant196_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear136_out1);
        let add159_out1 = (constant197_out1.clone())
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear137_out1);
        let shape54_out1: [i64; 3] = {
            let axes = &add157_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape55_out1: [i64; 3] = {
            let axes = &add158_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape56_out1: [i64; 3] = {
            let axes = &add159_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze158_out1 = [gather88_out1 as i64];
        let unsqueeze159_out1 = [gather89_out1 as i64];
        let gather90_out1 = shape54_out1[0] as i64;
        let gather91_out1 = shape54_out1[1] as i64;
        let gather92_out1 = shape55_out1[0] as i64;
        let gather93_out1 = shape55_out1[1] as i64;
        let gather94_out1 = shape56_out1[0] as i64;
        let gather95_out1 = shape56_out1[1] as i64;
        let concat43_out1: [i64; 3usize] = [
            &unsqueeze158_out1[..],
            &unsqueeze159_out1[..],
            &constant199_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let unsqueeze160_out1 = [gather90_out1 as i64];
        let unsqueeze161_out1 = [gather91_out1 as i64];
        let unsqueeze162_out1 = [gather92_out1 as i64];
        let unsqueeze163_out1 = [gather93_out1 as i64];
        let unsqueeze164_out1 = [gather94_out1 as i64];
        let unsqueeze165_out1 = [gather95_out1 as i64];
        let concat44_out1: [i64; 4usize] = [
            &unsqueeze160_out1[..],
            &unsqueeze161_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat45_out1: [i64; 4usize] = [
            &unsqueeze162_out1[..],
            &unsqueeze163_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat46_out1: [i64; 4usize] = [
            &unsqueeze164_out1[..],
            &unsqueeze165_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape42_out1 = add157_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat44_out1));
        let reshape43_out1 = add158_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat45_out1));
        let reshape44_out1 = add159_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat46_out1));
        let transpose57_out1 = reshape42_out1.permute([0, 2, 1, 3]);
        let transpose58_out1 = reshape44_out1.permute([0, 2, 1, 3]);
        let transpose59_out1 = reshape43_out1.permute([0, 2, 3, 1]);
        let matmul85_k_corrected = transpose59_out1.permute([0, 1, 3, 2]);
        let (matmul86_out1,) = {
            let q = transpose57_out1;
            let k = matmul85_k_corrected;
            let v = transpose58_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1.clone();
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul86_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                None,
                burn::tensor::ops::AttentionModuleOptions {
                    scale: None,
                    softcap: None,
                    is_causal: false,
                    ..Default::default()
                },
            );
            let matmul86_out1 = {
                let dims = matmul86_out1.dims();
                matmul86_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul86_out1,)
        };
        let transpose60_out1 = matmul86_out1.permute([0, 2, 1, 3]);
        let reshape45_out1 = transpose60_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat43_out1));
        let linear138_out1 = self.linear138.forward(reshape45_out1);
        let add161_out1 = layernormalization24_out1.add(linear138_out1);
        let layernormalization25_out1 = {
            let dtype = add161_out1.dtype();
            self.layernormalization25
                .forward(add161_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear139_out1 = self.linear139.forward(layernormalization25_out1.clone());
        let mul63_out1 = linear139_out1
            .clone()
            .mul((constant215_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow11_out1 = linear139_out1
            .clone()
            .powf((constant216_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul64_out1 = pow11_out1
            .mul((constant217_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add162_out1 = linear139_out1.add(mul64_out1);
        let mul65_out1 = add162_out1
            .mul((constant218_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let tanh11_out1 = mul65_out1.tanh();
        let add163_out1 = tanh11_out1
            .add((constant171_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul66_out1 = mul63_out1.mul(add163_out1);
        let linear140_out1 = self.linear140.forward(mul66_out1);
        let add164_out1 = linear140_out1.add(layernormalization25_out1);
        let layernormalization26_out1 = {
            let dtype = add164_out1.dtype();
            self.layernormalization26
                .forward(add164_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let shape58_out1: [i64; 3] = {
            let axes = &layernormalization26_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let linear141_out1 = self.linear141.forward(layernormalization26_out1.clone());
        let linear142_out1 = self.linear142.forward(layernormalization26_out1.clone());
        let linear143_out1 = self.linear143.forward(layernormalization26_out1.clone());
        let gather96_out1 = shape58_out1[0] as i64;
        let gather97_out1 = shape58_out1[1] as i64;
        let add165_out1 = (constant195_out1)
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear141_out1);
        let add166_out1 = (constant196_out1)
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear142_out1);
        let add167_out1 = (constant197_out1)
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear143_out1);
        let shape59_out1: [i64; 3] = {
            let axes = &add165_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape60_out1: [i64; 3] = {
            let axes = &add166_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let shape61_out1: [i64; 3] = {
            let axes = &add167_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let unsqueeze166_out1 = [gather96_out1 as i64];
        let unsqueeze167_out1 = [gather97_out1 as i64];
        let gather98_out1 = shape59_out1[0] as i64;
        let gather99_out1 = shape59_out1[1] as i64;
        let gather100_out1 = shape60_out1[0] as i64;
        let gather101_out1 = shape60_out1[1] as i64;
        let gather102_out1 = shape61_out1[0] as i64;
        let gather103_out1 = shape61_out1[1] as i64;
        let concat47_out1: [i64; 3usize] = [
            &unsqueeze166_out1[..],
            &unsqueeze167_out1[..],
            &constant199_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let unsqueeze168_out1 = [gather98_out1 as i64];
        let unsqueeze169_out1 = [gather99_out1 as i64];
        let unsqueeze170_out1 = [gather100_out1 as i64];
        let unsqueeze171_out1 = [gather101_out1 as i64];
        let unsqueeze172_out1 = [gather102_out1 as i64];
        let unsqueeze173_out1 = [gather103_out1 as i64];
        let concat48_out1: [i64; 4usize] = [
            &unsqueeze168_out1[..],
            &unsqueeze169_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat49_out1: [i64; 4usize] = [
            &unsqueeze170_out1[..],
            &unsqueeze171_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let concat50_out1: [i64; 4usize] = [
            &unsqueeze172_out1[..],
            &unsqueeze173_out1[..],
            &constant204_out1[..],
            &constant205_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let reshape46_out1 = add165_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat48_out1));
        let reshape47_out1 = add166_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat49_out1));
        let reshape48_out1 = add167_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat50_out1));
        let transpose61_out1 = reshape46_out1.permute([0, 2, 1, 3]);
        let transpose62_out1 = reshape48_out1.permute([0, 2, 1, 3]);
        let transpose63_out1 = reshape47_out1.permute([0, 2, 3, 1]);
        let matmul93_k_corrected = transpose63_out1.permute([0, 1, 3, 2]);
        let (matmul94_out1,) = {
            let q = transpose61_out1;
            let k = matmul93_k_corrected;
            let v = transpose62_out1;
            let groups = q.dims()[1] / k.dims()[1];
            let (k, v) = if groups > 1 {
                let [batch, kv_heads, k_len, k_dim] = k.dims();
                let v_dim = v.dims()[3];
                (
                    k
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, k_dim])
                        .reshape([batch, kv_heads * groups, k_len, k_dim]),
                    v
                        .unsqueeze_dim::<5>(2)
                        .expand([batch, kv_heads, groups, k_len, v_dim])
                        .reshape([batch, kv_heads * groups, k_len, v_dim]),
                )
            } else {
                (k, v)
            };
            let score_bias = where3_out1;
            let hidden_rows = score_bias
                .clone()
                .max_dim(3)
                .equal_elem(f32::NEG_INFINITY);
            let matmul94_out1 = burn::tensor::module::attention(
                q,
                k,
                v,
                None,
                Some(score_bias),
                None,
                burn::tensor::ops::AttentionModuleOptions {
                    scale: None,
                    softcap: None,
                    is_causal: false,
                    ..Default::default()
                },
            );
            let matmul94_out1 = {
                let dims = matmul94_out1.dims();
                matmul94_out1.mask_fill(hidden_rows.expand(dims), 0.0)
            };
            (matmul94_out1,)
        };
        let transpose64_out1 = matmul94_out1.permute([0, 2, 1, 3]);
        let reshape49_out1 = transpose64_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat47_out1));
        let linear144_out1 = self.linear144.forward(reshape49_out1);
        let add169_out1 = layernormalization26_out1.add(linear144_out1);
        let layernormalization27_out1 = {
            let dtype = add169_out1.dtype();
            self.layernormalization27
                .forward(add169_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear145_out1 = self.linear145.forward(layernormalization27_out1.clone());
        let mul69_out1 = linear145_out1
            .clone()
            .mul((constant215_out1).unsqueeze_dims(&[0isize, 1isize]));
        let pow12_out1 = linear145_out1
            .clone()
            .powf((constant216_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul70_out1 = pow12_out1
            .mul((constant217_out1).unsqueeze_dims(&[0isize, 1isize]));
        let add170_out1 = linear145_out1.add(mul70_out1);
        let mul71_out1 = add170_out1
            .mul((constant218_out1).unsqueeze_dims(&[0isize, 1isize]));
        let tanh12_out1 = mul71_out1.tanh();
        let add171_out1 = tanh12_out1
            .add((constant171_out1).unsqueeze_dims(&[0isize, 1isize]));
        let mul72_out1 = mul69_out1.mul(add171_out1);
        let linear146_out1 = self.linear146.forward(mul72_out1);
        let add172_out1 = linear146_out1.add(layernormalization27_out1);
        let layernormalization28_out1 = {
            let dtype = add172_out1.dtype();
            self.layernormalization28
                .forward(add172_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let linear147_out1 = self.linear147.forward(layernormalization28_out1);
        let shape63_out1: [i64; 3] = {
            let axes = &linear147_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather104_out1 = shape63_out1[0] as i64;
        let gather105_out1 = shape63_out1[1] as i64;
        let unsqueeze174_out1 = [gather104_out1 as i64];
        let unsqueeze175_out1 = [gather105_out1 as i64];
        let constant225_out1: [i64; 1] = [-1i64];
        let concat51_out1: [i64; 3usize] = [
            &unsqueeze174_out1[..],
            &unsqueeze175_out1[..],
            &constant225_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let constant226_out1 = self.constant226.val();
        let equal3_out1 = Tensor::<
            1,
            burn::tensor::Int,
        >::from_data(
                burn::tensor::TensorData::from(&concat51_out1 as &[i64]),
                (self.device(), burn::tensor::DType::I64),
            )
            .equal(constant226_out1);
        let constant227_out1 = self.constant227.val();
        let where4_out1 = Tensor::<
            1,
            burn::tensor::Int,
        >::from_data(
                burn::tensor::TensorData::from(&concat51_out1 as &[i64]),
                (self.device(), burn::tensor::DType::I64),
            )
            .mask_where(equal3_out1, constant227_out1);
        let expand3_out1 = {
            let onnx_shape: [i64; 3usize] = TryInto::<
                [i64; 3usize],
            >::try_into(where4_out1.to_data().convert::<i64>().as_slice().unwrap())
                .unwrap();
            let input_dims = slice1_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..2usize {
                let dim_offset = 1usize + i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            slice1_out1.expand(shape)
        };
        let concat52_out1 = burn::tensor::Tensor::cat(
            [linear147_out1, expand3_out1.clone()].into(),
            2,
        );
        let shape64_out1: [i64; 3] = {
            let axes = &concat52_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let transpose65_out1 = concat52_out1.permute([1, 0, 2]);
        let gather106_out1 = shape64_out1[0] as i64;
        let unsqueeze176_out1 = [gather106_out1 as i64];
        let constant162_out1: [i64; 1] = [256i64];
        let constant228_out1: [i64; 1] = [2i64];
        let concat53_out1: [i64; 3usize] = [
            &constant228_out1[..],
            &unsqueeze176_out1[..],
            &constant162_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let constantofshape2_out1 = Tensor::<
            1,
        >::from_data(
                burn::tensor::TensorData::from([0f32 as f64]),
                (self.device(), burn::tensor::DType::F32),
            )
            .reshape([1, 1, 1])
            .expand(concat53_out1);
        let (lstm2_out1, lstm2_out2, lstm2_out3) = {
            let (output_seq, final_state) = self
                .lstm2
                .forward(
                    transpose65_out1,
                    Some(
                        LstmState::new(
                            constantofshape2_out1.clone(),
                            constantofshape2_out1,
                        ),
                    ),
                );
            (
                {
                    let [seq_len, batch_size, _] = output_seq.dims();
                    let reshaped = output_seq
                        .reshape([seq_len, batch_size, 2, 256usize]);
                    reshaped.swap_dims(1, 2)
                },
                final_state.hidden,
                final_state.cell,
            )
        };
        let transpose66_out1 = lstm2_out1.permute([0, 2, 1, 3]);
        let reshape50_out1 = transpose66_out1
            .reshape(burn::tensor::ZeroDimPlaceholders([0, 0, -1]));
        let transpose67_out1 = reshape50_out1.permute([1, 0, 2]);
        let layernormalization29_out1 = {
            let dtype = transpose67_out1.dtype();
            self.layernormalization29
                .forward(transpose67_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let mul73_out1 = add71_out1.mul(layernormalization29_out1);
        let add173_out1 = mul73_out1.add(transpose4_out1);
        let concat54_out1 = burn::tensor::Tensor::cat(
            [add173_out1, expand3_out1.clone()].into(),
            2,
        );
        let shape65_out1: [i64; 3] = {
            let axes = &concat54_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let transpose68_out1 = concat54_out1.permute([1, 0, 2]);
        let gather107_out1 = shape65_out1[0] as i64;
        let unsqueeze177_out1 = [gather107_out1 as i64];
        let concat55_out1: [i64; 3usize] = [
            &constant228_out1[..],
            &unsqueeze177_out1[..],
            &constant162_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let constantofshape3_out1 = Tensor::<
            1,
        >::from_data(
                burn::tensor::TensorData::from([0f32 as f64]),
                (self.device(), burn::tensor::DType::F32),
            )
            .reshape([1, 1, 1])
            .expand(concat55_out1);
        let (lstm3_out1, lstm3_out2, lstm3_out3) = {
            let (output_seq, final_state) = self
                .lstm3
                .forward(
                    transpose68_out1,
                    Some(
                        LstmState::new(
                            constantofshape3_out1.clone(),
                            constantofshape3_out1,
                        ),
                    ),
                );
            (
                {
                    let [seq_len, batch_size, _] = output_seq.dims();
                    let reshaped = output_seq
                        .reshape([seq_len, batch_size, 2, 256usize]);
                    reshaped.swap_dims(1, 2)
                },
                final_state.hidden,
                final_state.cell,
            )
        };
        let transpose69_out1 = lstm3_out1.permute([0, 2, 1, 3]);
        let reshape51_out1 = transpose69_out1
            .reshape(burn::tensor::ZeroDimPlaceholders([0, 0, -1]));
        let transpose70_out1 = reshape51_out1.permute([1, 0, 2]);
        let layernormalization30_out1 = {
            let dtype = transpose70_out1.dtype();
            self.layernormalization30
                .forward(transpose70_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let mul74_out1 = add72_out1.mul(layernormalization30_out1);
        let add174_out1 = mul74_out1.add(transpose6_out1);
        let concat56_out1 = burn::tensor::Tensor::cat(
            [add174_out1, expand3_out1.clone()].into(),
            2,
        );
        let shape66_out1: [i64; 3] = {
            let axes = &concat56_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let transpose71_out1 = concat56_out1.permute([1, 0, 2]);
        let gather108_out1 = shape66_out1[0] as i64;
        let unsqueeze178_out1 = [gather108_out1 as i64];
        let concat57_out1: [i64; 3usize] = [
            &constant228_out1[..],
            &unsqueeze178_out1[..],
            &constant162_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let constantofshape4_out1 = Tensor::<
            1,
        >::from_data(
                burn::tensor::TensorData::from([0f32 as f64]),
                (self.device(), burn::tensor::DType::F32),
            )
            .reshape([1, 1, 1])
            .expand(concat57_out1);
        let (lstm4_out1, lstm4_out2, lstm4_out3) = {
            let (output_seq, final_state) = self
                .lstm4
                .forward(
                    transpose71_out1,
                    Some(
                        LstmState::new(
                            constantofshape4_out1.clone(),
                            constantofshape4_out1,
                        ),
                    ),
                );
            (
                {
                    let [seq_len, batch_size, _] = output_seq.dims();
                    let reshaped = output_seq
                        .reshape([seq_len, batch_size, 2, 256usize]);
                    reshaped.swap_dims(1, 2)
                },
                final_state.hidden,
                final_state.cell,
            )
        };
        let transpose72_out1 = lstm4_out1.permute([0, 2, 1, 3]);
        let reshape52_out1 = transpose72_out1
            .reshape(burn::tensor::ZeroDimPlaceholders([0, 0, -1]));
        let transpose73_out1 = reshape52_out1.permute([1, 0, 2]);
        let layernormalization31_out1 = {
            let dtype = transpose73_out1.dtype();
            self.layernormalization31
                .forward(transpose73_out1.cast(burn::tensor::DType::F32))
                .cast(dtype)
        };
        let mul75_out1 = add73_out1.mul(layernormalization31_out1);
        let add175_out1 = mul75_out1.add(transpose8_out1);
        let concat58_out1 = burn::tensor::Tensor::cat(
            [add175_out1, expand3_out1].into(),
            2,
        );
        let shape67_out1: [i64; 3] = {
            let axes = &concat58_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let transpose74_out1 = concat58_out1.clone().permute([1, 0, 2]);
        let transpose75_out1 = concat58_out1.permute([0, 2, 1]);
        let gather109_out1 = shape67_out1[0] as i64;
        let unsqueeze179_out1 = [gather109_out1 as i64];
        let concat59_out1: [i64; 3usize] = [
            &constant228_out1[..],
            &unsqueeze179_out1[..],
            &constant162_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let constantofshape5_out1 = Tensor::<
            1,
        >::from_data(
                burn::tensor::TensorData::from([0f32 as f64]),
                (self.device(), burn::tensor::DType::F32),
            )
            .reshape([1, 1, 1])
            .expand(concat59_out1);
        let (lstm5_out1, lstm5_out2, lstm5_out3) = {
            let (output_seq, final_state) = self
                .lstm5
                .forward(
                    transpose74_out1,
                    Some(
                        LstmState::new(
                            constantofshape5_out1.clone(),
                            constantofshape5_out1,
                        ),
                    ),
                );
            (
                {
                    let [seq_len, batch_size, _] = output_seq.dims();
                    let reshaped = output_seq
                        .reshape([seq_len, batch_size, 2, 256usize]);
                    reshaped.swap_dims(1, 2)
                },
                final_state.hidden,
                final_state.cell,
            )
        };
        let transpose76_out1 = lstm5_out1.permute([0, 2, 1, 3]);
        let reshape53_out1 = transpose76_out1
            .reshape(burn::tensor::ZeroDimPlaceholders([0, 0, -1]));
        let transpose77_out1 = reshape53_out1.permute([1, 0, 2]);
        let linear148_out1 = self.linear148.forward(transpose77_out1);
        let sigmoid1_out1 = burn::tensor::activation::sigmoid(linear148_out1);
        let reducesum1_out1 = {
            sigmoid1_out1.sum_dim(2usize).squeeze_dims::<2usize>(&[2])
        };
        let div13_out1 = reducesum1_out1.div((speed).unsqueeze_dims(&[0isize]));
        let round1_out1 = div13_out1.round();
        let clip1_out1 = round1_out1.clamp_min(1f64);
        let cast14_out1 = clip1_out1.int().cast(burn::tensor::DType::I64);
        let gather110_out1 = {
            let sliced = cast14_out1.slice(s![0, ..]);
            sliced.squeeze_dim::<1usize>(0)
        };
        let cumsum1_out1 = gather110_out1.cumsum(0);
        let gather111_out1 = { cumsum1_out1.clone().slice(s![- 1]) };
        let slice163_out1 = cumsum1_out1.clone().slice(s![0.. - 1]);
        let unsqueeze180_out1: Tensor<2, Int> = cumsum1_out1.unsqueeze_dims::<2>(&[1]);
        let cast15_out1 = slice163_out1.float().cast(burn::tensor::DType::F32);
        let range1_out1 = {
            let (start, limit, delta) = (
                0i64,
                (gather111_out1).into_scalar::<i64>(),
                1i64,
            );
            assert!(delta != 0);
            let n = (((limit as i128 - start as i128) as f64) / delta as f64)
                .ceil()
                .max(0.0) as i64;
            Tensor::arange(0..n, self.device())
                .cast(burn::tensor::DType::I64)
                .mul_scalar(delta)
                .add_scalar(start)
        };
        let constant247_out1 = self.constant247.val();
        let concat60_out1 = burn::tensor::Tensor::cat(
            [constant247_out1, cast15_out1].into(),
            0,
        );
        let unsqueeze181_out1: Tensor<2, Int> = range1_out1.unsqueeze_dims::<2>(&[0]);
        let unsqueeze182_out1: Tensor<2> = concat60_out1.unsqueeze_dims::<2>(&[1]);
        let cast16_out1 = unsqueeze181_out1
            .clone()
            .float()
            .cast(burn::tensor::DType::F32);
        let less1_out1 = unsqueeze181_out1.lower(unsqueeze180_out1);
        let greaterorequal1_out1 = cast16_out1.greater_equal(unsqueeze182_out1);
        let and1_out1 = greaterorequal1_out1.bool_and(less1_out1);
        let cast17_out1 = and1_out1.float().cast(burn::tensor::DType::F32);
        let matmul100_out1 = transpose75_out1
            .matmul(cast17_out1.clone().unsqueeze::<3usize>());
        let matmul101_out1 = transpose19_out1.matmul(cast17_out1.unsqueeze::<3usize>());
        let transpose78_out1 = matmul100_out1.clone().permute([0, 2, 1]);
        let transpose79_out1 = matmul100_out1.permute([2, 0, 1]);
        let conv1d4_out1 = self.conv1d4.forward(matmul101_out1.clone());
        let shape68_out1: [i64; 3] = {
            let axes = &transpose78_out1.dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let gather112_out1 = shape68_out1[0] as i64;
        let unsqueeze183_out1 = [gather112_out1 as i64];
        let concat61_out1: [i64; 3usize] = [
            &constant228_out1[..],
            &unsqueeze183_out1[..],
            &constant162_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let constantofshape6_out1 = Tensor::<
            1,
        >::from_data(
                burn::tensor::TensorData::from([0f32 as f64]),
                (self.device(), burn::tensor::DType::F32),
            )
            .reshape([1, 1, 1])
            .expand(concat61_out1);
        let (lstm6_out1, lstm6_out2, lstm6_out3) = {
            let (output_seq, final_state) = self
                .lstm6
                .forward(
                    transpose79_out1,
                    Some(
                        LstmState::new(
                            constantofshape6_out1.clone(),
                            constantofshape6_out1,
                        ),
                    ),
                );
            (
                {
                    let [seq_len, batch_size, _] = output_seq.dims();
                    let reshaped = output_seq
                        .reshape([seq_len, batch_size, 2, 256usize]);
                    reshaped.swap_dims(1, 2)
                },
                final_state.hidden,
                final_state.cell,
            )
        };
        let transpose80_out1 = lstm6_out1.permute([0, 2, 1, 3]);
        let reshape54_out1 = transpose80_out1
            .reshape(burn::tensor::ZeroDimPlaceholders([0, 0, -1]));
        let transpose81_out1 = reshape54_out1.permute([1, 2, 0]);
        let reducemean1_out1 = { transpose81_out1.clone().mean_dim(2usize) };
        let sub2_out1 = transpose81_out1.clone().sub(reducemean1_out1);
        let mul76_out1 = sub2_out1.clone().mul(sub2_out1.clone());
        let reducemean2_out1 = { mul76_out1.mean_dim(2usize) };
        let constant253_out1 = self.constant253.val();
        let add176_out1 = reducemean2_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt25_out1 = add176_out1.sqrt();
        let div14_out1 = sub2_out1.div(sqrt25_out1);
        let mul77_out1 = add1_out1.mul(div14_out1.clone());
        let mul78_out1 = add7_out1.mul(div14_out1);
        let add177_out1 = mul77_out1.add(slice12_out1);
        let add178_out1 = mul78_out1.add(slice24_out1);
        let leakyrelu4_out1 = burn::tensor::activation::leaky_relu(
            add177_out1,
            0.20000000298023224,
        );
        let leakyrelu5_out1 = burn::tensor::activation::leaky_relu(
            add178_out1,
            0.20000000298023224,
        );
        let conv1d5_out1 = self.conv1d5.forward(leakyrelu4_out1);
        let conv1d6_out1 = self.conv1d6.forward(leakyrelu5_out1);
        let reducemean3_out1 = { conv1d5_out1.clone().mean_dim(2usize) };
        let reducemean4_out1 = { conv1d6_out1.clone().mean_dim(2usize) };
        let sub3_out1 = conv1d5_out1.sub(reducemean3_out1);
        let sub4_out1 = conv1d6_out1.sub(reducemean4_out1);
        let mul79_out1 = sub3_out1.clone().mul(sub3_out1.clone());
        let mul80_out1 = sub4_out1.clone().mul(sub4_out1.clone());
        let reducemean5_out1 = { mul79_out1.mean_dim(2usize) };
        let reducemean6_out1 = { mul80_out1.mean_dim(2usize) };
        let add179_out1 = reducemean5_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add180_out1 = reducemean6_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt26_out1 = add179_out1.sqrt();
        let sqrt27_out1 = add180_out1.sqrt();
        let div15_out1 = sub3_out1.div(sqrt26_out1);
        let div16_out1 = sub4_out1.div(sqrt27_out1);
        let mul81_out1 = add2_out1.mul(div15_out1);
        let mul82_out1 = add8_out1.mul(div16_out1);
        let add181_out1 = mul81_out1.add(slice14_out1);
        let add182_out1 = mul82_out1.add(slice26_out1);
        let leakyrelu6_out1 = burn::tensor::activation::leaky_relu(
            add181_out1,
            0.20000000298023224,
        );
        let leakyrelu7_out1 = burn::tensor::activation::leaky_relu(
            add182_out1,
            0.20000000298023224,
        );
        let conv1d7_out1 = self.conv1d7.forward(leakyrelu6_out1);
        let conv1d8_out1 = self.conv1d8.forward(leakyrelu7_out1);
        let add183_out1 = conv1d7_out1.add(transpose81_out1.clone());
        let add184_out1 = conv1d8_out1.add(transpose81_out1);
        let constant262_out1 = self.constant262.val();
        let div17_out1 = add183_out1
            .div((constant262_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let div18_out1 = add184_out1
            .div((constant262_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let reducemean7_out1 = { div17_out1.clone().mean_dim(2usize) };
        let resize1_out1 = self.resize1.forward(div17_out1.clone());
        let reducemean8_out1 = { div18_out1.clone().mean_dim(2usize) };
        let resize2_out1 = self.resize2.forward(div18_out1.clone());
        let sub5_out1 = div17_out1.sub(reducemean7_out1);
        let conv1d9_out1 = self.conv1d9.forward(resize1_out1);
        let sub6_out1 = div18_out1.sub(reducemean8_out1);
        let conv1d10_out1 = self.conv1d10.forward(resize2_out1);
        let mul83_out1 = sub5_out1.clone().mul(sub5_out1.clone());
        let mul84_out1 = sub6_out1.clone().mul(sub6_out1.clone());
        let reducemean9_out1 = { mul83_out1.mean_dim(2usize) };
        let reducemean10_out1 = { mul84_out1.mean_dim(2usize) };
        let add185_out1 = reducemean9_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add186_out1 = reducemean10_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt28_out1 = add185_out1.sqrt();
        let sqrt29_out1 = add186_out1.sqrt();
        let div19_out1 = sub5_out1.div(sqrt28_out1);
        let div20_out1 = sub6_out1.div(sqrt29_out1);
        let mul85_out1 = add3_out1.mul(div19_out1);
        let mul86_out1 = add9_out1.mul(div20_out1);
        let add187_out1 = mul85_out1.add(slice16_out1);
        let add188_out1 = mul86_out1.add(slice28_out1);
        let leakyrelu8_out1 = burn::tensor::activation::leaky_relu(
            add187_out1,
            0.20000000298023224,
        );
        let leakyrelu9_out1 = burn::tensor::activation::leaky_relu(
            add188_out1,
            0.20000000298023224,
        );
        let convtranspose1d1_out1 = self.convtranspose1d1.forward(leakyrelu8_out1);
        let convtranspose1d2_out1 = self.convtranspose1d2.forward(leakyrelu9_out1);
        let conv1d11_out1 = self.conv1d11.forward(convtranspose1d1_out1);
        let conv1d12_out1 = self.conv1d12.forward(convtranspose1d2_out1);
        let reducemean11_out1 = { conv1d11_out1.clone().mean_dim(2usize) };
        let reducemean12_out1 = { conv1d12_out1.clone().mean_dim(2usize) };
        let sub7_out1 = conv1d11_out1.sub(reducemean11_out1);
        let sub8_out1 = conv1d12_out1.sub(reducemean12_out1);
        let mul87_out1 = sub7_out1.clone().mul(sub7_out1.clone());
        let mul88_out1 = sub8_out1.clone().mul(sub8_out1.clone());
        let reducemean13_out1 = { mul87_out1.mean_dim(2usize) };
        let reducemean14_out1 = { mul88_out1.mean_dim(2usize) };
        let add189_out1 = reducemean13_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add190_out1 = reducemean14_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt30_out1 = add189_out1.sqrt();
        let sqrt31_out1 = add190_out1.sqrt();
        let div21_out1 = sub7_out1.div(sqrt30_out1);
        let div22_out1 = sub8_out1.div(sqrt31_out1);
        let mul89_out1 = add4_out1.mul(div21_out1);
        let mul90_out1 = add10_out1.mul(div22_out1);
        let add191_out1 = mul89_out1.add(slice18_out1);
        let add192_out1 = mul90_out1.add(slice30_out1);
        let leakyrelu10_out1 = burn::tensor::activation::leaky_relu(
            add191_out1,
            0.20000000298023224,
        );
        let leakyrelu11_out1 = burn::tensor::activation::leaky_relu(
            add192_out1,
            0.20000000298023224,
        );
        let conv1d13_out1 = self.conv1d13.forward(leakyrelu10_out1);
        let conv1d14_out1 = self.conv1d14.forward(leakyrelu11_out1);
        let add193_out1 = conv1d13_out1.add(conv1d9_out1);
        let add194_out1 = conv1d14_out1.add(conv1d10_out1);
        let div23_out1 = add193_out1
            .div((constant262_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let div24_out1 = add194_out1
            .div((constant262_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let reducemean15_out1 = { div23_out1.clone().mean_dim(2usize) };
        let reducemean16_out1 = { div24_out1.clone().mean_dim(2usize) };
        let sub9_out1 = div23_out1.clone().sub(reducemean15_out1);
        let sub10_out1 = div24_out1.clone().sub(reducemean16_out1);
        let mul91_out1 = sub9_out1.clone().mul(sub9_out1.clone());
        let mul92_out1 = sub10_out1.clone().mul(sub10_out1.clone());
        let reducemean17_out1 = { mul91_out1.mean_dim(2usize) };
        let reducemean18_out1 = { mul92_out1.mean_dim(2usize) };
        let add195_out1 = reducemean17_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add196_out1 = reducemean18_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt32_out1 = add195_out1.sqrt();
        let sqrt33_out1 = add196_out1.sqrt();
        let div25_out1 = sub9_out1.div(sqrt32_out1);
        let div26_out1 = sub10_out1.div(sqrt33_out1);
        let mul93_out1 = add5_out1.mul(div25_out1);
        let mul94_out1 = add11_out1.mul(div26_out1);
        let add197_out1 = mul93_out1.add(slice20_out1);
        let add198_out1 = mul94_out1.add(slice32_out1);
        let leakyrelu12_out1 = burn::tensor::activation::leaky_relu(
            add197_out1,
            0.20000000298023224,
        );
        let leakyrelu13_out1 = burn::tensor::activation::leaky_relu(
            add198_out1,
            0.20000000298023224,
        );
        let conv1d15_out1 = self.conv1d15.forward(leakyrelu12_out1);
        let conv1d16_out1 = self.conv1d16.forward(leakyrelu13_out1);
        let reducemean19_out1 = { conv1d15_out1.clone().mean_dim(2usize) };
        let reducemean20_out1 = { conv1d16_out1.clone().mean_dim(2usize) };
        let sub11_out1 = conv1d15_out1.sub(reducemean19_out1);
        let sub12_out1 = conv1d16_out1.sub(reducemean20_out1);
        let mul95_out1 = sub11_out1.clone().mul(sub11_out1.clone());
        let mul96_out1 = sub12_out1.clone().mul(sub12_out1.clone());
        let reducemean21_out1 = { mul95_out1.mean_dim(2usize) };
        let reducemean22_out1 = { mul96_out1.mean_dim(2usize) };
        let add199_out1 = reducemean21_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add200_out1 = reducemean22_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt34_out1 = add199_out1.sqrt();
        let sqrt35_out1 = add200_out1.sqrt();
        let div27_out1 = sub11_out1.div(sqrt34_out1);
        let div28_out1 = sub12_out1.div(sqrt35_out1);
        let mul97_out1 = add6_out1.mul(div27_out1);
        let mul98_out1 = add12_out1.mul(div28_out1);
        let add201_out1 = mul97_out1.add(slice22_out1);
        let add202_out1 = mul98_out1.add(slice34_out1);
        let leakyrelu14_out1 = burn::tensor::activation::leaky_relu(
            add201_out1,
            0.20000000298023224,
        );
        let leakyrelu15_out1 = burn::tensor::activation::leaky_relu(
            add202_out1,
            0.20000000298023224,
        );
        let conv1d17_out1 = self.conv1d17.forward(leakyrelu14_out1);
        let conv1d18_out1 = self.conv1d18.forward(leakyrelu15_out1);
        let add203_out1 = conv1d17_out1.add(div23_out1);
        let add204_out1 = conv1d18_out1.add(div24_out1);
        let div29_out1 = add203_out1
            .div((constant262_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let div30_out1 = add204_out1
            .div((constant262_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let conv1d19_out1 = self.conv1d19.forward(div29_out1);
        let conv1d20_out1 = self.conv1d20.forward(div30_out1);
        let squeeze1_out1 = conv1d19_out1.squeeze_dims::<2>(&[1]);
        let squeeze2_out1 = conv1d20_out1.squeeze_dims::<2>(&[1]);
        let reshape55_out1 = squeeze1_out1
            .reshape(burn::tensor::ZeroDimPlaceholders([1, -1]));
        let reshape56_out1 = squeeze2_out1
            .reshape(burn::tensor::ZeroDimPlaceholders([1, -1]));
        let unsqueeze184_out1: Tensor<3> = reshape55_out1.unsqueeze_dims::<3>(&[1]);
        let unsqueeze185_out1: Tensor<3> = reshape56_out1.unsqueeze_dims::<3>(&[1]);
        let conv1d21_out1 = self.conv1d21.forward(unsqueeze184_out1.clone());
        let conv1d22_out1 = self.conv1d22.forward(unsqueeze185_out1);
        let resize3_out1 = self.resize3.forward(unsqueeze184_out1);
        let concat62_out1 = burn::tensor::Tensor::cat(
            [matmul101_out1, conv1d21_out1.clone(), conv1d22_out1.clone()].into(),
            1,
        );
        let transpose82_out1 = resize3_out1.permute([0, 2, 1]);
        let reducemean23_out1 = { concat62_out1.clone().mean_dim(2usize) };
        let conv1d23_out1 = self.conv1d23.forward(concat62_out1.clone());
        let constant297_out1 = self.constant297.val();
        let mul99_out1 = transpose82_out1.clone().mul(constant297_out1);
        let constant298_out1 = 10f32;
        let greater1_out1 = transpose82_out1.greater_elem(constant298_out1);
        let sub13_out1 = concat62_out1.sub(reducemean23_out1);
        let constant299_out1 = self.constant299.val();
        let div31_out1 = mul99_out1
            .div((constant299_out1).unsqueeze_dims(&[0isize, 1isize]));
        let cast18_out1 = greater1_out1.float().cast(burn::tensor::DType::F32);
        let mul100_out1 = sub13_out1.clone().mul(sub13_out1.clone());
        let floor1_out1 = div31_out1.clone().floor();
        let reducemean24_out1 = { mul100_out1.mean_dim(2usize) };
        let sub14_out1 = div31_out1.sub(floor1_out1);
        let add205_out1 = reducemean24_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let transpose83_out1 = sub14_out1.permute([0, 2, 1]);
        let sqrt36_out1 = add205_out1.sqrt();
        let resize4_out1 = self.resize4.forward(transpose83_out1);
        let div32_out1 = sub13_out1.div(sqrt36_out1);
        let transpose84_out1 = resize4_out1.permute([0, 2, 1]);
        let mul101_out1 = add13_out1.mul(div32_out1);
        let cumsum2_out1 = transpose84_out1.cumsum(1);
        let add206_out1 = mul101_out1.add(slice36_out1);
        let constant302_out1 = self.constant302.val();
        let mul102_out1 = cumsum2_out1
            .mul((constant302_out1).unsqueeze_dims(&[0isize, 1isize]));
        let leakyrelu16_out1 = burn::tensor::activation::leaky_relu(
            add206_out1,
            0.20000000298023224,
        );
        let constant303_out1 = self.constant303.val();
        let mul103_out1 = mul102_out1
            .mul((constant303_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let conv1d24_out1 = self.conv1d24.forward(leakyrelu16_out1);
        let transpose85_out1 = mul103_out1.permute([0, 2, 1]);
        let reducemean25_out1 = { conv1d24_out1.clone().mean_dim(2usize) };
        let constant306_out1 = self.constant306.val();
        let mul104_out1 = transpose85_out1
            .mul((constant306_out1).unsqueeze_dims(&[0isize, 1isize]));
        let sub15_out1 = conv1d24_out1.sub(reducemean25_out1);
        let resize5_out1 = self.resize5.forward(mul104_out1);
        let mul105_out1 = sub15_out1.clone().mul(sub15_out1.clone());
        let transpose86_out1 = resize5_out1.permute([0, 2, 1]);
        let reducemean26_out1 = { mul105_out1.mean_dim(2usize) };
        let sin1_out1 = transpose86_out1.sin();
        let add207_out1 = reducemean26_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant307_out1 = self.constant307.val();
        let mul106_out1 = sin1_out1
            .mul((constant307_out1).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt37_out1 = add207_out1.sqrt();
        let mul107_out1 = mul106_out1.mul(cast18_out1);
        let div33_out1 = sub15_out1.div(sqrt37_out1);
        let linear149_out1 = self.linear149.forward(mul107_out1);
        let mul108_out1 = add14_out1.mul(div33_out1);
        let constant309_out1 = self.constant309.val();
        let add208_out1 = (constant309_out1)
            .unsqueeze_dims(&[0isize, 1isize])
            .add(linear149_out1);
        let add209_out1 = mul108_out1.add(slice38_out1);
        let tanh13_out1 = add208_out1.tanh();
        let leakyrelu17_out1 = burn::tensor::activation::leaky_relu(
            add209_out1,
            0.20000000298023224,
        );
        let transpose87_out1 = tanh13_out1.permute([0, 2, 1]);
        let conv1d25_out1 = self.conv1d25.forward(leakyrelu17_out1);
        let squeeze3_out1 = transpose87_out1.squeeze_dims::<2>(&[1]);
        let add210_out1 = conv1d25_out1.add(conv1d23_out1);
        let shape69_out1: [i64; 2] = {
            let axes = &squeeze3_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let div34_out1 = add210_out1
            .div((constant262_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let gather113_out1 = shape69_out1[1] as i64;
        let concat63_out1 = burn::tensor::Tensor::cat(
            [
                div34_out1,
                conv1d4_out1.clone(),
                conv1d21_out1.clone(),
                conv1d22_out1.clone(),
            ]
                .into(),
            1,
        );
        let unsqueeze186_out1 = [gather113_out1 as i64];
        let reducemean27_out1 = { concat63_out1.clone().mean_dim(2usize) };
        let conv1d26_out1 = self.conv1d26.forward(concat63_out1.clone());
        let concat64_out1: [i64; 3usize] = [
            &constant157_out1[..],
            &constant157_out1[..],
            &unsqueeze186_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let sub16_out1 = concat63_out1.sub(reducemean27_out1);
        let reshape57_out1 = squeeze3_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat64_out1));
        let mul109_out1 = sub16_out1.clone().mul(sub16_out1.clone());
        let pad1_out1 = reshape57_out1
            .pad(
                [(0usize, 0usize), (0usize, 0usize), (10usize, 10usize)],
                burn::tensor::ops::PadMode::Reflect,
            );
        let reducemean28_out1 = { mul109_out1.mean_dim(2usize) };
        let shape70_out1: [i64; 3] = {
            let axes = &pad1_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let add211_out1 = reducemean28_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let gather114_out1 = shape70_out1[1] as i64;
        let gather115_out1 = shape70_out1[2] as i64;
        let sqrt38_out1 = add211_out1.sqrt();
        let unsqueeze187_out1 = [gather114_out1 as i64];
        let unsqueeze188_out1 = [gather115_out1 as i64];
        let div35_out1 = sub16_out1.div(sqrt38_out1);
        let concat65_out1: [i64; 2usize] = [
            &unsqueeze187_out1[..],
            &unsqueeze188_out1[..],
        ]
            .concat()
            .try_into()
            .unwrap();
        let mul110_out1 = add15_out1.mul(div35_out1);
        let reshape58_out1 = pad1_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat65_out1));
        let add212_out1 = mul110_out1.add(slice40_out1);
        let constant316_out1 = self.constant316.val();
        let stft1_out1 = {
            let (
                signal,
                window,
                n_fft,
                hop_length,
            ): (_, Option<Tensor<1>>, usize, usize) = (
                {
                    let signal = reshape58_out1;
                    signal
                },
                Some(constant316_out1),
                20usize,
                5usize,
            );
            assert!(hop_length <= n_fft, "STFT frame_step must not exceed frame_length");
            let device = signal.device();
            let frames: Tensor<3> = signal.unfold(1, n_fft, hop_length);
            let windowed = if let Some(window) = window {
                frames.mul(window.reshape([1, 1, n_fft]))
            } else {
                frames
            };
            let dft_dtype = if device.supports_dtype(DType::F64) {
                DType::F64
            } else {
                DType::F32
            };
            let windowed = windowed.cast(dft_dtype);
            let n_freqs = if true { n_fft / 2 + 1 } else { n_fft };
            let mut angles = alloc::vec::Vec::with_capacity(n_freqs * n_fft);
            for k in 0..n_freqs {
                for n in 0..n_fft {
                    angles
                        .push(
                            2.0_f64 * core::f64::consts::PI * k as f64 * n as f64
                                / n_fft as f64,
                        );
                }
            }
            let angles: Tensor<2> = Tensor::from_data(
                    TensorData::new(angles, [n_freqs, n_fft]),
                    (&device, dft_dtype),
                )
                .transpose();
            let real = angles.clone().cos();
            let imag = angles.sin().neg();
            let [batch, n_frames, _] = windowed.dims();
            let flat = windowed.reshape([batch * n_frames, n_fft]);
            let real: Tensor<3> = flat
                .clone()
                .matmul(real)
                .reshape([batch, n_frames, n_freqs])
                .cast(burn::tensor::DType::F32);
            let imag: Tensor<3> = flat
                .matmul(imag)
                .reshape([batch, n_frames, n_freqs])
                .cast(burn::tensor::DType::F32);
            Tensor::stack::<4>(alloc::vec![real, imag], 3)
        };
        let leakyrelu18_out1 = burn::tensor::activation::leaky_relu(
            add212_out1,
            0.20000000298023224,
        );
        let transpose88_out1 = stft1_out1.permute([0, 2, 1, 3]);
        let conv1d27_out1 = self.conv1d27.forward(leakyrelu18_out1);
        let gather116_out1 = {
            let sliced = transpose88_out1.clone().slice(s![.., .., .., 0]);
            sliced.squeeze_dim::<3usize>(3)
        };
        let gather117_out1 = {
            let sliced = transpose88_out1.slice(s![.., .., .., 1]);
            sliced.squeeze_dim::<3usize>(3)
        };
        let reducemean29_out1 = { conv1d27_out1.clone().mean_dim(2usize) };
        let constant320_out1 = self.constant320.val();
        let pow13_out1 = gather116_out1
            .clone()
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow14_out1 = gather117_out1
            .clone()
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let div36_out1 = gather117_out1.clone().div(gather116_out1.clone());
        let constant321_out1 = 0f32;
        let greater2_out1 = gather117_out1.greater_elem(constant321_out1);
        let less2_out1 = gather116_out1.lower_elem(constant321_out1);
        let sub17_out1 = conv1d27_out1.sub(reducemean29_out1);
        let add213_out1 = pow13_out1.add(pow14_out1);
        let atan1_out1 = div36_out1.atan();
        let mul111_out1 = sub17_out1.clone().mul(sub17_out1.clone());
        let sqrt39_out1 = add213_out1.sqrt();
        let add214_out1 = atan1_out1
            .clone()
            .add((constant303_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sub18_out1 = atan1_out1
            .clone()
            .sub((constant303_out1).unsqueeze_dims(&[0isize, 1isize]));
        let reducemean30_out1 = { mul111_out1.mean_dim(2usize) };
        let where5_out1 = sub18_out1.mask_where(greater2_out1, add214_out1);
        let add215_out1 = reducemean30_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let where6_out1 = atan1_out1.mask_where(less2_out1, where5_out1);
        let sqrt40_out1 = add215_out1.sqrt();
        let concat66_out1 = burn::tensor::Tensor::cat(
            [sqrt39_out1, where6_out1].into(),
            1,
        );
        let div37_out1 = sub17_out1.div(sqrt40_out1);
        let conv1d28_out1 = self.conv1d28.forward(concat66_out1.clone());
        let conv1d29_out1 = self.conv1d29.forward(concat66_out1);
        let mul112_out1 = add16_out1.mul(div37_out1);
        let reducemean31_out1 = { conv1d28_out1.clone().mean_dim(2usize) };
        let reducemean32_out1 = { conv1d29_out1.clone().mean_dim(2usize) };
        let add216_out1 = mul112_out1.add(slice42_out1);
        let sub19_out1 = conv1d28_out1.clone().sub(reducemean31_out1);
        let sub20_out1 = conv1d29_out1.clone().sub(reducemean32_out1);
        let leakyrelu19_out1 = burn::tensor::activation::leaky_relu(
            add216_out1,
            0.20000000298023224,
        );
        let mul113_out1 = sub19_out1.clone().mul(sub19_out1.clone());
        let mul114_out1 = sub20_out1.clone().mul(sub20_out1.clone());
        let conv1d30_out1 = self.conv1d30.forward(leakyrelu19_out1);
        let reducemean33_out1 = { mul113_out1.mean_dim(2usize) };
        let reducemean34_out1 = { mul114_out1.mean_dim(2usize) };
        let add217_out1 = conv1d30_out1.add(conv1d26_out1);
        let add218_out1 = reducemean33_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add219_out1 = reducemean34_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let div38_out1 = add217_out1
            .div((constant262_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt41_out1 = add218_out1.sqrt();
        let sqrt42_out1 = add219_out1.sqrt();
        let concat67_out1 = burn::tensor::Tensor::cat(
            [
                div38_out1,
                conv1d4_out1.clone(),
                conv1d21_out1.clone(),
                conv1d22_out1.clone(),
            ]
                .into(),
            1,
        );
        let div39_out1 = sub19_out1.div(sqrt41_out1);
        let div40_out1 = sub20_out1.div(sqrt42_out1);
        let reducemean35_out1 = { concat67_out1.clone().mean_dim(2usize) };
        let conv1d31_out1 = self.conv1d31.forward(concat67_out1.clone());
        let mul115_out1 = add23_out1.mul(div39_out1);
        let mul116_out1 = add47_out1.mul(div40_out1);
        let sub21_out1 = concat67_out1.sub(reducemean35_out1);
        let add220_out1 = mul115_out1.add(slice56_out1);
        let add221_out1 = mul116_out1.add(slice104_out1);
        let mul117_out1 = sub21_out1.clone().mul(sub21_out1.clone());
        let constant329_out1 = self.constant329.val();
        let mul118_out1 = constant329_out1.mul(add220_out1.clone());
        let constant330_out1 = self.constant330.val();
        let mul119_out1 = constant330_out1.mul(add221_out1.clone());
        let reducemean36_out1 = { mul117_out1.mean_dim(2usize) };
        let sin2_out1 = mul118_out1.sin();
        let sin3_out1 = mul119_out1.sin();
        let add222_out1 = reducemean36_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow15_out1 = sin2_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow16_out1 = sin3_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt43_out1 = add222_out1.sqrt();
        let constant331_out1 = self.constant331.val();
        let mul120_out1 = constant331_out1.mul(pow15_out1);
        let constant332_out1 = self.constant332.val();
        let mul121_out1 = constant332_out1.mul(pow16_out1);
        let div41_out1 = sub21_out1.div(sqrt43_out1);
        let add223_out1 = add220_out1.add(mul120_out1);
        let add224_out1 = add221_out1.add(mul121_out1);
        let mul122_out1 = add17_out1.mul(div41_out1);
        let conv1d32_out1 = self.conv1d32.forward(add223_out1);
        let conv1d33_out1 = self.conv1d33.forward(add224_out1);
        let add225_out1 = mul122_out1.add(slice44_out1);
        let reducemean37_out1 = { conv1d32_out1.clone().mean_dim(2usize) };
        let reducemean38_out1 = { conv1d33_out1.clone().mean_dim(2usize) };
        let leakyrelu20_out1 = burn::tensor::activation::leaky_relu(
            add225_out1,
            0.20000000298023224,
        );
        let sub22_out1 = conv1d32_out1.sub(reducemean37_out1);
        let sub23_out1 = conv1d33_out1.sub(reducemean38_out1);
        let conv1d34_out1 = self.conv1d34.forward(leakyrelu20_out1);
        let mul123_out1 = sub22_out1.clone().mul(sub22_out1.clone());
        let mul124_out1 = sub23_out1.clone().mul(sub23_out1.clone());
        let reducemean39_out1 = { conv1d34_out1.clone().mean_dim(2usize) };
        let reducemean40_out1 = { mul123_out1.mean_dim(2usize) };
        let reducemean41_out1 = { mul124_out1.mean_dim(2usize) };
        let sub24_out1 = conv1d34_out1.sub(reducemean39_out1);
        let add226_out1 = reducemean40_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add227_out1 = reducemean41_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul125_out1 = sub24_out1.clone().mul(sub24_out1.clone());
        let sqrt44_out1 = add226_out1.sqrt();
        let sqrt45_out1 = add227_out1.sqrt();
        let reducemean42_out1 = { mul125_out1.mean_dim(2usize) };
        let div42_out1 = sub22_out1.div(sqrt44_out1);
        let div43_out1 = sub23_out1.div(sqrt45_out1);
        let add228_out1 = reducemean42_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let mul126_out1 = add24_out1.mul(div42_out1);
        let mul127_out1 = add48_out1.mul(div43_out1);
        let sqrt46_out1 = add228_out1.sqrt();
        let add229_out1 = mul126_out1.add(slice58_out1);
        let add230_out1 = mul127_out1.add(slice106_out1);
        let div44_out1 = sub24_out1.div(sqrt46_out1);
        let constant339_out1 = self.constant339.val();
        let mul128_out1 = constant339_out1.mul(add229_out1.clone());
        let constant340_out1 = self.constant340.val();
        let mul129_out1 = constant340_out1.mul(add230_out1.clone());
        let mul130_out1 = add18_out1.mul(div44_out1);
        let sin4_out1 = mul128_out1.sin();
        let sin5_out1 = mul129_out1.sin();
        let add231_out1 = mul130_out1.add(slice46_out1);
        let pow17_out1 = sin4_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow18_out1 = sin5_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let leakyrelu21_out1 = burn::tensor::activation::leaky_relu(
            add231_out1,
            0.20000000298023224,
        );
        let constant341_out1 = self.constant341.val();
        let mul131_out1 = constant341_out1.mul(pow17_out1);
        let constant342_out1 = self.constant342.val();
        let mul132_out1 = constant342_out1.mul(pow18_out1);
        let conv1d35_out1 = self.conv1d35.forward(leakyrelu21_out1);
        let add232_out1 = add229_out1.add(mul131_out1);
        let add233_out1 = add230_out1.add(mul132_out1);
        let add234_out1 = conv1d35_out1.add(conv1d31_out1);
        let conv1d36_out1 = self.conv1d36.forward(add232_out1);
        let conv1d37_out1 = self.conv1d37.forward(add233_out1);
        let div45_out1 = add234_out1
            .div((constant262_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add235_out1 = conv1d36_out1.add(conv1d28_out1);
        let add236_out1 = conv1d37_out1.add(conv1d29_out1);
        let concat68_out1 = burn::tensor::Tensor::cat(
            [
                div45_out1,
                conv1d4_out1.clone(),
                conv1d21_out1.clone(),
                conv1d22_out1.clone(),
            ]
                .into(),
            1,
        );
        let reducemean43_out1 = { add235_out1.clone().mean_dim(2usize) };
        let reducemean44_out1 = { add236_out1.clone().mean_dim(2usize) };
        let reducemean45_out1 = { concat68_out1.clone().mean_dim(2usize) };
        let conv1d38_out1 = self.conv1d38.forward(concat68_out1.clone());
        let sub25_out1 = add235_out1.clone().sub(reducemean43_out1);
        let sub26_out1 = add236_out1.clone().sub(reducemean44_out1);
        let sub27_out1 = concat68_out1.sub(reducemean45_out1);
        let mul133_out1 = sub25_out1.clone().mul(sub25_out1.clone());
        let mul134_out1 = sub26_out1.clone().mul(sub26_out1.clone());
        let mul135_out1 = sub27_out1.clone().mul(sub27_out1.clone());
        let reducemean46_out1 = { mul133_out1.mean_dim(2usize) };
        let reducemean47_out1 = { mul134_out1.mean_dim(2usize) };
        let reducemean48_out1 = { mul135_out1.mean_dim(2usize) };
        let add237_out1 = reducemean46_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add238_out1 = reducemean47_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add239_out1 = reducemean48_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt47_out1 = add237_out1.sqrt();
        let sqrt48_out1 = add238_out1.sqrt();
        let sqrt49_out1 = add239_out1.sqrt();
        let div46_out1 = sub25_out1.div(sqrt47_out1);
        let div47_out1 = sub26_out1.div(sqrt48_out1);
        let div48_out1 = sub27_out1.div(sqrt49_out1);
        let mul136_out1 = add25_out1.mul(div46_out1);
        let mul137_out1 = add49_out1.mul(div47_out1);
        let mul138_out1 = add19_out1.mul(div48_out1);
        let add240_out1 = mul136_out1.add(slice60_out1);
        let add241_out1 = mul137_out1.add(slice108_out1);
        let add242_out1 = mul138_out1.add(slice48_out1);
        let constant350_out1 = self.constant350.val();
        let mul139_out1 = constant350_out1.mul(add240_out1.clone());
        let constant351_out1 = self.constant351.val();
        let mul140_out1 = constant351_out1.mul(add241_out1.clone());
        let leakyrelu22_out1 = burn::tensor::activation::leaky_relu(
            add242_out1,
            0.20000000298023224,
        );
        let sin6_out1 = mul139_out1.sin();
        let sin7_out1 = mul140_out1.sin();
        let conv1d39_out1 = self.conv1d39.forward(leakyrelu22_out1);
        let pow19_out1 = sin6_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow20_out1 = sin7_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let reducemean49_out1 = { conv1d39_out1.clone().mean_dim(2usize) };
        let constant354_out1 = self.constant354.val();
        let mul141_out1 = constant354_out1.mul(pow19_out1);
        let constant355_out1 = self.constant355.val();
        let mul142_out1 = constant355_out1.mul(pow20_out1);
        let sub28_out1 = conv1d39_out1.sub(reducemean49_out1);
        let add243_out1 = add240_out1.add(mul141_out1);
        let add244_out1 = add241_out1.add(mul142_out1);
        let mul143_out1 = sub28_out1.clone().mul(sub28_out1.clone());
        let conv1d40_out1 = self.conv1d40.forward(add243_out1);
        let conv1d41_out1 = self.conv1d41.forward(add244_out1);
        let reducemean50_out1 = { mul143_out1.mean_dim(2usize) };
        let reducemean51_out1 = { conv1d40_out1.clone().mean_dim(2usize) };
        let reducemean52_out1 = { conv1d41_out1.clone().mean_dim(2usize) };
        let add245_out1 = reducemean50_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sub29_out1 = conv1d40_out1.sub(reducemean51_out1);
        let sub30_out1 = conv1d41_out1.sub(reducemean52_out1);
        let sqrt50_out1 = add245_out1.sqrt();
        let mul144_out1 = sub29_out1.clone().mul(sub29_out1.clone());
        let mul145_out1 = sub30_out1.clone().mul(sub30_out1.clone());
        let div49_out1 = sub28_out1.div(sqrt50_out1);
        let reducemean53_out1 = { mul144_out1.mean_dim(2usize) };
        let reducemean54_out1 = { mul145_out1.mean_dim(2usize) };
        let mul146_out1 = add20_out1.mul(div49_out1);
        let add246_out1 = reducemean53_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add247_out1 = reducemean54_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add248_out1 = mul146_out1.add(slice50_out1);
        let sqrt51_out1 = add246_out1.sqrt();
        let sqrt52_out1 = add247_out1.sqrt();
        let leakyrelu23_out1 = burn::tensor::activation::leaky_relu(
            add248_out1,
            0.20000000298023224,
        );
        let div50_out1 = sub29_out1.div(sqrt51_out1);
        let div51_out1 = sub30_out1.div(sqrt52_out1);
        let conv1d42_out1 = self.conv1d42.forward(leakyrelu23_out1);
        let mul147_out1 = add26_out1.mul(div50_out1);
        let mul148_out1 = add50_out1.mul(div51_out1);
        let add249_out1 = conv1d42_out1.add(conv1d38_out1);
        let add250_out1 = mul147_out1.add(slice62_out1);
        let add251_out1 = mul148_out1.add(slice110_out1);
        let div52_out1 = add249_out1
            .div((constant262_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant362_out1 = self.constant362.val();
        let mul149_out1 = constant362_out1.mul(add250_out1.clone());
        let constant363_out1 = self.constant363.val();
        let mul150_out1 = constant363_out1.mul(add251_out1.clone());
        let concat69_out1 = burn::tensor::Tensor::cat(
            [div52_out1, conv1d4_out1, conv1d21_out1, conv1d22_out1].into(),
            1,
        );
        let sin8_out1 = mul149_out1.sin();
        let sin9_out1 = mul150_out1.sin();
        let reducemean55_out1 = { concat69_out1.clone().mean_dim(2usize) };
        let resize6_out1 = self.resize6.forward(concat69_out1.clone());
        let pow21_out1 = sin8_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow22_out1 = sin9_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sub31_out1 = concat69_out1.sub(reducemean55_out1);
        let conv1d43_out1 = self.conv1d43.forward(resize6_out1);
        let constant365_out1 = self.constant365.val();
        let mul151_out1 = constant365_out1.mul(pow21_out1);
        let constant366_out1 = self.constant366.val();
        let mul152_out1 = constant366_out1.mul(pow22_out1);
        let mul153_out1 = sub31_out1.clone().mul(sub31_out1.clone());
        let add252_out1 = add250_out1.add(mul151_out1);
        let add253_out1 = add251_out1.add(mul152_out1);
        let reducemean56_out1 = { mul153_out1.mean_dim(2usize) };
        let conv1d44_out1 = self.conv1d44.forward(add252_out1);
        let conv1d45_out1 = self.conv1d45.forward(add253_out1);
        let add254_out1 = reducemean56_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add255_out1 = conv1d44_out1.add(add235_out1);
        let add256_out1 = conv1d45_out1.add(add236_out1);
        let sqrt53_out1 = add254_out1.sqrt();
        let reducemean57_out1 = { add255_out1.clone().mean_dim(2usize) };
        let reducemean58_out1 = { add256_out1.clone().mean_dim(2usize) };
        let div53_out1 = sub31_out1.div(sqrt53_out1);
        let sub32_out1 = add255_out1.clone().sub(reducemean57_out1);
        let sub33_out1 = add256_out1.clone().sub(reducemean58_out1);
        let mul154_out1 = add21_out1.mul(div53_out1);
        let mul155_out1 = sub32_out1.clone().mul(sub32_out1.clone());
        let mul156_out1 = sub33_out1.clone().mul(sub33_out1.clone());
        let add257_out1 = mul154_out1.add(slice52_out1);
        let reducemean59_out1 = { mul155_out1.mean_dim(2usize) };
        let reducemean60_out1 = { mul156_out1.mean_dim(2usize) };
        let leakyrelu24_out1 = burn::tensor::activation::leaky_relu(
            add257_out1,
            0.20000000298023224,
        );
        let add258_out1 = reducemean59_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add259_out1 = reducemean60_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let convtranspose1d3_out1 = self.convtranspose1d3.forward(leakyrelu24_out1);
        let sqrt54_out1 = add258_out1.sqrt();
        let sqrt55_out1 = add259_out1.sqrt();
        let conv1d46_out1 = self.conv1d46.forward(convtranspose1d3_out1);
        let div54_out1 = sub32_out1.div(sqrt54_out1);
        let div55_out1 = sub33_out1.div(sqrt55_out1);
        let reducemean61_out1 = { conv1d46_out1.clone().mean_dim(2usize) };
        let mul157_out1 = add27_out1.mul(div54_out1);
        let mul158_out1 = add51_out1.mul(div55_out1);
        let sub34_out1 = conv1d46_out1.sub(reducemean61_out1);
        let add260_out1 = mul157_out1.add(slice64_out1);
        let add261_out1 = mul158_out1.add(slice112_out1);
        let mul159_out1 = sub34_out1.clone().mul(sub34_out1.clone());
        let constant375_out1 = self.constant375.val();
        let mul160_out1 = constant375_out1.mul(add260_out1.clone());
        let constant376_out1 = self.constant376.val();
        let mul161_out1 = constant376_out1.mul(add261_out1.clone());
        let reducemean62_out1 = { mul159_out1.mean_dim(2usize) };
        let sin10_out1 = mul160_out1.sin();
        let sin11_out1 = mul161_out1.sin();
        let add262_out1 = reducemean62_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow23_out1 = sin10_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow24_out1 = sin11_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt56_out1 = add262_out1.sqrt();
        let constant377_out1 = self.constant377.val();
        let mul162_out1 = constant377_out1.mul(pow23_out1);
        let constant378_out1 = self.constant378.val();
        let mul163_out1 = constant378_out1.mul(pow24_out1);
        let div56_out1 = sub34_out1.div(sqrt56_out1);
        let add263_out1 = add260_out1.add(mul162_out1);
        let add264_out1 = add261_out1.add(mul163_out1);
        let mul164_out1 = add22_out1.mul(div56_out1);
        let conv1d47_out1 = self.conv1d47.forward(add263_out1);
        let conv1d48_out1 = self.conv1d48.forward(add264_out1);
        let add265_out1 = mul164_out1.add(slice54_out1);
        let reducemean63_out1 = { conv1d47_out1.clone().mean_dim(2usize) };
        let reducemean64_out1 = { conv1d48_out1.clone().mean_dim(2usize) };
        let leakyrelu25_out1 = burn::tensor::activation::leaky_relu(
            add265_out1,
            0.20000000298023224,
        );
        let sub35_out1 = conv1d47_out1.sub(reducemean63_out1);
        let sub36_out1 = conv1d48_out1.sub(reducemean64_out1);
        let conv1d49_out1 = self.conv1d49.forward(leakyrelu25_out1);
        let mul165_out1 = sub35_out1.clone().mul(sub35_out1.clone());
        let mul166_out1 = sub36_out1.clone().mul(sub36_out1.clone());
        let add266_out1 = conv1d49_out1.add(conv1d43_out1);
        let reducemean65_out1 = { mul165_out1.mean_dim(2usize) };
        let reducemean66_out1 = { mul166_out1.mean_dim(2usize) };
        let div57_out1 = add266_out1
            .div((constant262_out1).unsqueeze_dims(&[0isize, 1isize]));
        let add267_out1 = reducemean65_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add268_out1 = reducemean66_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let leakyrelu26_out1 = burn::tensor::activation::leaky_relu(
            div57_out1,
            0.10000000149011612,
        );
        let sqrt57_out1 = add267_out1.sqrt();
        let sqrt58_out1 = add268_out1.sqrt();
        let convtranspose1d4_out1 = self.convtranspose1d4.forward(leakyrelu26_out1);
        let div58_out1 = sub35_out1.div(sqrt57_out1);
        let div59_out1 = sub36_out1.div(sqrt58_out1);
        let mul167_out1 = add28_out1.mul(div58_out1);
        let mul168_out1 = add52_out1.mul(div59_out1);
        let add269_out1 = mul167_out1.add(slice66_out1);
        let add270_out1 = mul168_out1.add(slice114_out1);
        let constant387_out1 = self.constant387.val();
        let mul169_out1 = constant387_out1.mul(add269_out1.clone());
        let constant388_out1 = self.constant388.val();
        let mul170_out1 = constant388_out1.mul(add270_out1.clone());
        let sin12_out1 = mul169_out1.sin();
        let sin13_out1 = mul170_out1.sin();
        let pow25_out1 = sin12_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow26_out1 = sin13_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant389_out1 = self.constant389.val();
        let mul171_out1 = constant389_out1.mul(pow25_out1);
        let constant390_out1 = self.constant390.val();
        let mul172_out1 = constant390_out1.mul(pow26_out1);
        let add271_out1 = add269_out1.add(mul171_out1);
        let add272_out1 = add270_out1.add(mul172_out1);
        let conv1d50_out1 = self.conv1d50.forward(add271_out1);
        let conv1d51_out1 = self.conv1d51.forward(add272_out1);
        let add273_out1 = conv1d50_out1.add(add255_out1);
        let add274_out1 = conv1d51_out1.add(add256_out1);
        let add275_out1 = convtranspose1d4_out1.add(add273_out1);
        let reducemean67_out1 = { add275_out1.clone().mean_dim(2usize) };
        let sub37_out1 = add275_out1.clone().sub(reducemean67_out1);
        let mul173_out1 = sub37_out1.clone().mul(sub37_out1.clone());
        let reducemean68_out1 = { mul173_out1.mean_dim(2usize) };
        let add276_out1 = reducemean68_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt59_out1 = add276_out1.sqrt();
        let div60_out1 = sub37_out1.div(sqrt59_out1);
        let mul174_out1 = add29_out1.mul(div60_out1.clone());
        let mul175_out1 = add35_out1.mul(div60_out1.clone());
        let mul176_out1 = add41_out1.mul(div60_out1);
        let add277_out1 = mul174_out1.add(slice68_out1);
        let add278_out1 = mul175_out1.add(slice80_out1);
        let add279_out1 = mul176_out1.add(slice92_out1);
        let constant395_out1 = self.constant395.val();
        let mul177_out1 = constant395_out1.mul(add277_out1.clone());
        let constant396_out1 = self.constant396.val();
        let mul178_out1 = constant396_out1.mul(add278_out1.clone());
        let constant397_out1 = self.constant397.val();
        let mul179_out1 = constant397_out1.mul(add279_out1.clone());
        let sin14_out1 = mul177_out1.sin();
        let sin15_out1 = mul178_out1.sin();
        let sin16_out1 = mul179_out1.sin();
        let pow27_out1 = sin14_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow28_out1 = sin15_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow29_out1 = sin16_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant398_out1 = self.constant398.val();
        let mul180_out1 = constant398_out1.mul(pow27_out1);
        let constant399_out1 = self.constant399.val();
        let mul181_out1 = constant399_out1.mul(pow28_out1);
        let constant400_out1 = self.constant400.val();
        let mul182_out1 = constant400_out1.mul(pow29_out1);
        let add280_out1 = add277_out1.add(mul180_out1);
        let add281_out1 = add278_out1.add(mul181_out1);
        let add282_out1 = add279_out1.add(mul182_out1);
        let conv1d52_out1 = self.conv1d52.forward(add280_out1);
        let conv1d53_out1 = self.conv1d53.forward(add281_out1);
        let conv1d54_out1 = self.conv1d54.forward(add282_out1);
        let reducemean69_out1 = { conv1d52_out1.clone().mean_dim(2usize) };
        let reducemean70_out1 = { conv1d53_out1.clone().mean_dim(2usize) };
        let reducemean71_out1 = { conv1d54_out1.clone().mean_dim(2usize) };
        let sub38_out1 = conv1d52_out1.sub(reducemean69_out1);
        let sub39_out1 = conv1d53_out1.sub(reducemean70_out1);
        let sub40_out1 = conv1d54_out1.sub(reducemean71_out1);
        let mul183_out1 = sub38_out1.clone().mul(sub38_out1.clone());
        let mul184_out1 = sub39_out1.clone().mul(sub39_out1.clone());
        let mul185_out1 = sub40_out1.clone().mul(sub40_out1.clone());
        let reducemean72_out1 = { mul183_out1.mean_dim(2usize) };
        let reducemean73_out1 = { mul184_out1.mean_dim(2usize) };
        let reducemean74_out1 = { mul185_out1.mean_dim(2usize) };
        let add283_out1 = reducemean72_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add284_out1 = reducemean73_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add285_out1 = reducemean74_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt60_out1 = add283_out1.sqrt();
        let sqrt61_out1 = add284_out1.sqrt();
        let sqrt62_out1 = add285_out1.sqrt();
        let div61_out1 = sub38_out1.div(sqrt60_out1);
        let div62_out1 = sub39_out1.div(sqrt61_out1);
        let div63_out1 = sub40_out1.div(sqrt62_out1);
        let mul186_out1 = add30_out1.mul(div61_out1);
        let mul187_out1 = add36_out1.mul(div62_out1);
        let mul188_out1 = add42_out1.mul(div63_out1);
        let add286_out1 = mul186_out1.add(slice70_out1);
        let add287_out1 = mul187_out1.add(slice82_out1);
        let add288_out1 = mul188_out1.add(slice94_out1);
        let constant407_out1 = self.constant407.val();
        let mul189_out1 = constant407_out1.mul(add286_out1.clone());
        let constant408_out1 = self.constant408.val();
        let mul190_out1 = constant408_out1.mul(add287_out1.clone());
        let constant409_out1 = self.constant409.val();
        let mul191_out1 = constant409_out1.mul(add288_out1.clone());
        let sin17_out1 = mul189_out1.sin();
        let sin18_out1 = mul190_out1.sin();
        let sin19_out1 = mul191_out1.sin();
        let pow30_out1 = sin17_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow31_out1 = sin18_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow32_out1 = sin19_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant410_out1 = self.constant410.val();
        let mul192_out1 = constant410_out1.mul(pow30_out1);
        let constant411_out1 = self.constant411.val();
        let mul193_out1 = constant411_out1.mul(pow31_out1);
        let constant412_out1 = self.constant412.val();
        let mul194_out1 = constant412_out1.mul(pow32_out1);
        let add289_out1 = add286_out1.add(mul192_out1);
        let add290_out1 = add287_out1.add(mul193_out1);
        let add291_out1 = add288_out1.add(mul194_out1);
        let conv1d55_out1 = self.conv1d55.forward(add289_out1);
        let conv1d56_out1 = self.conv1d56.forward(add290_out1);
        let conv1d57_out1 = self.conv1d57.forward(add291_out1);
        let add292_out1 = conv1d55_out1.add(add275_out1.clone());
        let add293_out1 = conv1d56_out1.add(add275_out1.clone());
        let add294_out1 = conv1d57_out1.add(add275_out1);
        let reducemean75_out1 = { add292_out1.clone().mean_dim(2usize) };
        let reducemean76_out1 = { add293_out1.clone().mean_dim(2usize) };
        let reducemean77_out1 = { add294_out1.clone().mean_dim(2usize) };
        let sub41_out1 = add292_out1.clone().sub(reducemean75_out1);
        let sub42_out1 = add293_out1.clone().sub(reducemean76_out1);
        let sub43_out1 = add294_out1.clone().sub(reducemean77_out1);
        let mul195_out1 = sub41_out1.clone().mul(sub41_out1.clone());
        let mul196_out1 = sub42_out1.clone().mul(sub42_out1.clone());
        let mul197_out1 = sub43_out1.clone().mul(sub43_out1.clone());
        let reducemean78_out1 = { mul195_out1.mean_dim(2usize) };
        let reducemean79_out1 = { mul196_out1.mean_dim(2usize) };
        let reducemean80_out1 = { mul197_out1.mean_dim(2usize) };
        let add295_out1 = reducemean78_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add296_out1 = reducemean79_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add297_out1 = reducemean80_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt63_out1 = add295_out1.sqrt();
        let sqrt64_out1 = add296_out1.sqrt();
        let sqrt65_out1 = add297_out1.sqrt();
        let div64_out1 = sub41_out1.div(sqrt63_out1);
        let div65_out1 = sub42_out1.div(sqrt64_out1);
        let div66_out1 = sub43_out1.div(sqrt65_out1);
        let mul198_out1 = add31_out1.mul(div64_out1);
        let mul199_out1 = add37_out1.mul(div65_out1);
        let mul200_out1 = add43_out1.mul(div66_out1);
        let add298_out1 = mul198_out1.add(slice72_out1);
        let add299_out1 = mul199_out1.add(slice84_out1);
        let add300_out1 = mul200_out1.add(slice96_out1);
        let constant419_out1 = self.constant419.val();
        let mul201_out1 = constant419_out1.mul(add298_out1.clone());
        let constant420_out1 = self.constant420.val();
        let mul202_out1 = constant420_out1.mul(add299_out1.clone());
        let constant421_out1 = self.constant421.val();
        let mul203_out1 = constant421_out1.mul(add300_out1.clone());
        let sin20_out1 = mul201_out1.sin();
        let sin21_out1 = mul202_out1.sin();
        let sin22_out1 = mul203_out1.sin();
        let pow33_out1 = sin20_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow34_out1 = sin21_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow35_out1 = sin22_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant422_out1 = self.constant422.val();
        let mul204_out1 = constant422_out1.mul(pow33_out1);
        let constant423_out1 = self.constant423.val();
        let mul205_out1 = constant423_out1.mul(pow34_out1);
        let constant424_out1 = self.constant424.val();
        let mul206_out1 = constant424_out1.mul(pow35_out1);
        let add301_out1 = add298_out1.add(mul204_out1);
        let add302_out1 = add299_out1.add(mul205_out1);
        let add303_out1 = add300_out1.add(mul206_out1);
        let conv1d58_out1 = self.conv1d58.forward(add301_out1);
        let conv1d59_out1 = self.conv1d59.forward(add302_out1);
        let conv1d60_out1 = self.conv1d60.forward(add303_out1);
        let reducemean81_out1 = { conv1d58_out1.clone().mean_dim(2usize) };
        let reducemean82_out1 = { conv1d59_out1.clone().mean_dim(2usize) };
        let reducemean83_out1 = { conv1d60_out1.clone().mean_dim(2usize) };
        let sub44_out1 = conv1d58_out1.sub(reducemean81_out1);
        let sub45_out1 = conv1d59_out1.sub(reducemean82_out1);
        let sub46_out1 = conv1d60_out1.sub(reducemean83_out1);
        let mul207_out1 = sub44_out1.clone().mul(sub44_out1.clone());
        let mul208_out1 = sub45_out1.clone().mul(sub45_out1.clone());
        let mul209_out1 = sub46_out1.clone().mul(sub46_out1.clone());
        let reducemean84_out1 = { mul207_out1.mean_dim(2usize) };
        let reducemean85_out1 = { mul208_out1.mean_dim(2usize) };
        let reducemean86_out1 = { mul209_out1.mean_dim(2usize) };
        let add304_out1 = reducemean84_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add305_out1 = reducemean85_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add306_out1 = reducemean86_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt66_out1 = add304_out1.sqrt();
        let sqrt67_out1 = add305_out1.sqrt();
        let sqrt68_out1 = add306_out1.sqrt();
        let div67_out1 = sub44_out1.div(sqrt66_out1);
        let div68_out1 = sub45_out1.div(sqrt67_out1);
        let div69_out1 = sub46_out1.div(sqrt68_out1);
        let mul210_out1 = add32_out1.mul(div67_out1);
        let mul211_out1 = add38_out1.mul(div68_out1);
        let mul212_out1 = add44_out1.mul(div69_out1);
        let add307_out1 = mul210_out1.add(slice74_out1);
        let add308_out1 = mul211_out1.add(slice86_out1);
        let add309_out1 = mul212_out1.add(slice98_out1);
        let constant431_out1 = self.constant431.val();
        let mul213_out1 = constant431_out1.mul(add307_out1.clone());
        let constant432_out1 = self.constant432.val();
        let mul214_out1 = constant432_out1.mul(add308_out1.clone());
        let constant433_out1 = self.constant433.val();
        let mul215_out1 = constant433_out1.mul(add309_out1.clone());
        let sin23_out1 = mul213_out1.sin();
        let sin24_out1 = mul214_out1.sin();
        let sin25_out1 = mul215_out1.sin();
        let pow36_out1 = sin23_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow37_out1 = sin24_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow38_out1 = sin25_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant434_out1 = self.constant434.val();
        let mul216_out1 = constant434_out1.mul(pow36_out1);
        let constant435_out1 = self.constant435.val();
        let mul217_out1 = constant435_out1.mul(pow37_out1);
        let constant436_out1 = self.constant436.val();
        let mul218_out1 = constant436_out1.mul(pow38_out1);
        let add310_out1 = add307_out1.add(mul216_out1);
        let add311_out1 = add308_out1.add(mul217_out1);
        let add312_out1 = add309_out1.add(mul218_out1);
        let conv1d61_out1 = self.conv1d61.forward(add310_out1);
        let conv1d62_out1 = self.conv1d62.forward(add311_out1);
        let conv1d63_out1 = self.conv1d63.forward(add312_out1);
        let add313_out1 = conv1d61_out1.add(add292_out1);
        let add314_out1 = conv1d62_out1.add(add293_out1);
        let add315_out1 = conv1d63_out1.add(add294_out1);
        let reducemean87_out1 = { add313_out1.clone().mean_dim(2usize) };
        let reducemean88_out1 = { add314_out1.clone().mean_dim(2usize) };
        let reducemean89_out1 = { add315_out1.clone().mean_dim(2usize) };
        let sub47_out1 = add313_out1.clone().sub(reducemean87_out1);
        let sub48_out1 = add314_out1.clone().sub(reducemean88_out1);
        let sub49_out1 = add315_out1.clone().sub(reducemean89_out1);
        let mul219_out1 = sub47_out1.clone().mul(sub47_out1.clone());
        let mul220_out1 = sub48_out1.clone().mul(sub48_out1.clone());
        let mul221_out1 = sub49_out1.clone().mul(sub49_out1.clone());
        let reducemean90_out1 = { mul219_out1.mean_dim(2usize) };
        let reducemean91_out1 = { mul220_out1.mean_dim(2usize) };
        let reducemean92_out1 = { mul221_out1.mean_dim(2usize) };
        let add316_out1 = reducemean90_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add317_out1 = reducemean91_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add318_out1 = reducemean92_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt69_out1 = add316_out1.sqrt();
        let sqrt70_out1 = add317_out1.sqrt();
        let sqrt71_out1 = add318_out1.sqrt();
        let div70_out1 = sub47_out1.div(sqrt69_out1);
        let div71_out1 = sub48_out1.div(sqrt70_out1);
        let div72_out1 = sub49_out1.div(sqrt71_out1);
        let mul222_out1 = add33_out1.mul(div70_out1);
        let mul223_out1 = add39_out1.mul(div71_out1);
        let mul224_out1 = add45_out1.mul(div72_out1);
        let add319_out1 = mul222_out1.add(slice76_out1);
        let add320_out1 = mul223_out1.add(slice88_out1);
        let add321_out1 = mul224_out1.add(slice100_out1);
        let constant443_out1 = self.constant443.val();
        let mul225_out1 = constant443_out1.mul(add319_out1.clone());
        let constant444_out1 = self.constant444.val();
        let mul226_out1 = constant444_out1.mul(add320_out1.clone());
        let constant445_out1 = self.constant445.val();
        let mul227_out1 = constant445_out1.mul(add321_out1.clone());
        let sin26_out1 = mul225_out1.sin();
        let sin27_out1 = mul226_out1.sin();
        let sin28_out1 = mul227_out1.sin();
        let pow39_out1 = sin26_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow40_out1 = sin27_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow41_out1 = sin28_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant446_out1 = self.constant446.val();
        let mul228_out1 = constant446_out1.mul(pow39_out1);
        let constant447_out1 = self.constant447.val();
        let mul229_out1 = constant447_out1.mul(pow40_out1);
        let constant448_out1 = self.constant448.val();
        let mul230_out1 = constant448_out1.mul(pow41_out1);
        let add322_out1 = add319_out1.add(mul228_out1);
        let add323_out1 = add320_out1.add(mul229_out1);
        let add324_out1 = add321_out1.add(mul230_out1);
        let conv1d64_out1 = self.conv1d64.forward(add322_out1);
        let conv1d65_out1 = self.conv1d65.forward(add323_out1);
        let conv1d66_out1 = self.conv1d66.forward(add324_out1);
        let reducemean93_out1 = { conv1d64_out1.clone().mean_dim(2usize) };
        let reducemean94_out1 = { conv1d65_out1.clone().mean_dim(2usize) };
        let reducemean95_out1 = { conv1d66_out1.clone().mean_dim(2usize) };
        let sub50_out1 = conv1d64_out1.sub(reducemean93_out1);
        let sub51_out1 = conv1d65_out1.sub(reducemean94_out1);
        let sub52_out1 = conv1d66_out1.sub(reducemean95_out1);
        let mul231_out1 = sub50_out1.clone().mul(sub50_out1.clone());
        let mul232_out1 = sub51_out1.clone().mul(sub51_out1.clone());
        let mul233_out1 = sub52_out1.clone().mul(sub52_out1.clone());
        let reducemean96_out1 = { mul231_out1.mean_dim(2usize) };
        let reducemean97_out1 = { mul232_out1.mean_dim(2usize) };
        let reducemean98_out1 = { mul233_out1.mean_dim(2usize) };
        let add325_out1 = reducemean96_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add326_out1 = reducemean97_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add327_out1 = reducemean98_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt72_out1 = add325_out1.sqrt();
        let sqrt73_out1 = add326_out1.sqrt();
        let sqrt74_out1 = add327_out1.sqrt();
        let div73_out1 = sub50_out1.div(sqrt72_out1);
        let div74_out1 = sub51_out1.div(sqrt73_out1);
        let div75_out1 = sub52_out1.div(sqrt74_out1);
        let mul234_out1 = add34_out1.mul(div73_out1);
        let mul235_out1 = add40_out1.mul(div74_out1);
        let mul236_out1 = add46_out1.mul(div75_out1);
        let add328_out1 = mul234_out1.add(slice78_out1);
        let add329_out1 = mul235_out1.add(slice90_out1);
        let add330_out1 = mul236_out1.add(slice102_out1);
        let constant455_out1 = self.constant455.val();
        let mul237_out1 = constant455_out1.mul(add328_out1.clone());
        let constant456_out1 = self.constant456.val();
        let mul238_out1 = constant456_out1.mul(add329_out1.clone());
        let constant457_out1 = self.constant457.val();
        let mul239_out1 = constant457_out1.mul(add330_out1.clone());
        let sin29_out1 = mul237_out1.sin();
        let sin30_out1 = mul238_out1.sin();
        let sin31_out1 = mul239_out1.sin();
        let pow42_out1 = sin29_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow43_out1 = sin30_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow44_out1 = sin31_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant458_out1 = self.constant458.val();
        let mul240_out1 = constant458_out1.mul(pow42_out1);
        let constant459_out1 = self.constant459.val();
        let mul241_out1 = constant459_out1.mul(pow43_out1);
        let constant460_out1 = self.constant460.val();
        let mul242_out1 = constant460_out1.mul(pow44_out1);
        let add331_out1 = add328_out1.add(mul240_out1);
        let add332_out1 = add329_out1.add(mul241_out1);
        let add333_out1 = add330_out1.add(mul242_out1);
        let conv1d67_out1 = self.conv1d67.forward(add331_out1);
        let conv1d68_out1 = self.conv1d68.forward(add332_out1);
        let conv1d69_out1 = self.conv1d69.forward(add333_out1);
        let add334_out1 = conv1d67_out1.add(add313_out1);
        let add335_out1 = conv1d68_out1.add(add314_out1);
        let add336_out1 = conv1d69_out1.add(add315_out1);
        let add337_out1 = add334_out1.add(add335_out1);
        let add338_out1 = add337_out1.add(add336_out1);
        let constant467_out1 = self.constant467.val();
        let div76_out1 = add338_out1
            .div((constant467_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let leakyrelu27_out1 = burn::tensor::activation::leaky_relu(
            div76_out1,
            0.10000000149011612,
        );
        let convtranspose1d5_out1 = self.convtranspose1d5.forward(leakyrelu27_out1);
        let pad2_out1 = convtranspose1d5_out1
            .pad(
                [(0usize, 0usize), (0usize, 0usize), (1usize, 0usize)],
                burn::tensor::ops::PadMode::Reflect,
            );
        let add339_out1 = pad2_out1.add(add274_out1);
        let reducemean99_out1 = { add339_out1.clone().mean_dim(2usize) };
        let sub53_out1 = add339_out1.clone().sub(reducemean99_out1);
        let mul243_out1 = sub53_out1.clone().mul(sub53_out1.clone());
        let reducemean100_out1 = { mul243_out1.mean_dim(2usize) };
        let add340_out1 = reducemean100_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt75_out1 = add340_out1.sqrt();
        let div77_out1 = sub53_out1.div(sqrt75_out1);
        let mul244_out1 = add53_out1.mul(div77_out1.clone());
        let mul245_out1 = add59_out1.mul(div77_out1.clone());
        let mul246_out1 = add65_out1.mul(div77_out1);
        let add341_out1 = mul244_out1.add(slice116_out1);
        let add342_out1 = mul245_out1.add(slice128_out1);
        let add343_out1 = mul246_out1.add(slice140_out1);
        (
            add341_out1,
            add342_out1,
            add343_out1,
            constant320_out1,
            constant253_out1,
            add54_out1,
            add60_out1,
            add66_out1,
            slice118_out1,
            slice130_out1,
            slice142_out1,
            add339_out1,
            add55_out1,
            add61_out1,
            add67_out1,
            slice120_out1,
            slice132_out1,
            slice144_out1,
            add56_out1,
            add62_out1,
            add68_out1,
            slice122_out1,
            slice134_out1,
            slice146_out1,
            add57_out1,
            add63_out1,
            add69_out1,
            slice124_out1,
            slice136_out1,
            slice148_out1,
            add58_out1,
            add64_out1,
            add70_out1,
            slice126_out1,
            slice138_out1,
            slice150_out1,
            constant467_out1,
            constant172_out1,
            constant174_out1,
        )
    }
}
#[derive(Module, Debug)]
pub struct Submodule3 {
    constant471: burn::module::Param<Tensor<3>>,
    constant472: burn::module::Param<Tensor<3>>,
    constant473: burn::module::Param<Tensor<3>>,
    constant474: burn::module::Param<Tensor<3>>,
    constant475: burn::module::Param<Tensor<3>>,
    constant476: burn::module::Param<Tensor<3>>,
    conv1d70: Conv1d,
    conv1d71: Conv1d,
    conv1d72: Conv1d,
    constant483: burn::module::Param<Tensor<3>>,
    constant484: burn::module::Param<Tensor<3>>,
    constant485: burn::module::Param<Tensor<3>>,
    constant486: burn::module::Param<Tensor<3>>,
    constant487: burn::module::Param<Tensor<3>>,
    constant488: burn::module::Param<Tensor<3>>,
    conv1d73: Conv1d,
    conv1d74: Conv1d,
    conv1d75: Conv1d,
    constant495: burn::module::Param<Tensor<3>>,
    constant496: burn::module::Param<Tensor<3>>,
    constant497: burn::module::Param<Tensor<3>>,
    constant498: burn::module::Param<Tensor<3>>,
    constant499: burn::module::Param<Tensor<3>>,
    constant500: burn::module::Param<Tensor<3>>,
    conv1d76: Conv1d,
    conv1d77: Conv1d,
    conv1d78: Conv1d,
    constant507: burn::module::Param<Tensor<3>>,
    constant508: burn::module::Param<Tensor<3>>,
    constant509: burn::module::Param<Tensor<3>>,
    constant510: burn::module::Param<Tensor<3>>,
    constant511: burn::module::Param<Tensor<3>>,
    constant512: burn::module::Param<Tensor<3>>,
    conv1d79: Conv1d,
    conv1d80: Conv1d,
    conv1d81: Conv1d,
    constant519: burn::module::Param<Tensor<3>>,
    constant520: burn::module::Param<Tensor<3>>,
    constant521: burn::module::Param<Tensor<3>>,
    constant522: burn::module::Param<Tensor<3>>,
    constant523: burn::module::Param<Tensor<3>>,
    constant524: burn::module::Param<Tensor<3>>,
    conv1d82: Conv1d,
    conv1d83: Conv1d,
    conv1d84: Conv1d,
    device: AllocationDevice,
}
impl Submodule3 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let constant471: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant472: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant473: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant474: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant475: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant476: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let conv1d70 = Conv1dConfig::new(128, 128, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d71 = Conv1dConfig::new(128, 128, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d72 = Conv1dConfig::new(128, 128, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant483: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant484: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant485: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant486: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant487: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant488: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let conv1d73 = Conv1dConfig::new(128, 128, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d74 = Conv1dConfig::new(128, 128, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d75 = Conv1dConfig::new(128, 128, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant495: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant496: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant497: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant498: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant499: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant500: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let conv1d76 = Conv1dConfig::new(128, 128, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(3)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d77 = Conv1dConfig::new(128, 128, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(9, 9))
            .with_dilation(3)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d78 = Conv1dConfig::new(128, 128, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(15, 15))
            .with_dilation(3)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant507: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant508: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant509: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant510: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant511: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant512: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let conv1d79 = Conv1dConfig::new(128, 128, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d80 = Conv1dConfig::new(128, 128, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d81 = Conv1dConfig::new(128, 128, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let constant519: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant520: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant521: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant522: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant523: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant524: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let conv1d82 = Conv1dConfig::new(128, 128, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(5)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d83 = Conv1dConfig::new(128, 128, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(15, 15))
            .with_dilation(5)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d84 = Conv1dConfig::new(128, 128, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(25, 25))
            .with_dilation(5)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        Self {
            constant471,
            constant472,
            constant473,
            constant474,
            constant475,
            constant476,
            conv1d70,
            conv1d71,
            conv1d72,
            constant483,
            constant484,
            constant485,
            constant486,
            constant487,
            constant488,
            conv1d73,
            conv1d74,
            conv1d75,
            constant495,
            constant496,
            constant497,
            constant498,
            constant499,
            constant500,
            conv1d76,
            conv1d77,
            conv1d78,
            constant507,
            constant508,
            constant509,
            constant510,
            constant511,
            constant512,
            conv1d79,
            conv1d80,
            conv1d81,
            constant519,
            constant520,
            constant521,
            constant522,
            constant523,
            constant524,
            conv1d82,
            conv1d83,
            conv1d84,
            device: AllocationDevice(device.clone()),
        }
    }
    #[allow(dead_code)]
    fn device(&self) -> &Device {
        &self.device.0
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    /// # Arguments
    /// - `add341_out1`: expected dtype `DType::F32`
    /// - `add342_out1`: expected dtype `DType::F32`
    /// - `add343_out1`: expected dtype `DType::F32`
    /// - `constant320_out1`: expected dtype `DType::F32`
    /// - `constant253_out1`: expected dtype `DType::F32`
    /// - `add54_out1`: expected dtype `DType::F32`
    /// - `add60_out1`: expected dtype `DType::F32`
    /// - `add66_out1`: expected dtype `DType::F32`
    /// - `slice118_out1`: expected dtype `DType::F32`
    /// - `slice130_out1`: expected dtype `DType::F32`
    /// - `slice142_out1`: expected dtype `DType::F32`
    /// - `add339_out1`: expected dtype `DType::F32`
    /// - `add55_out1`: expected dtype `DType::F32`
    /// - `add61_out1`: expected dtype `DType::F32`
    /// - `add67_out1`: expected dtype `DType::F32`
    /// - `slice120_out1`: expected dtype `DType::F32`
    /// - `slice132_out1`: expected dtype `DType::F32`
    /// - `slice144_out1`: expected dtype `DType::F32`
    /// - `add56_out1`: expected dtype `DType::F32`
    /// - `add62_out1`: expected dtype `DType::F32`
    /// - `add68_out1`: expected dtype `DType::F32`
    /// - `slice122_out1`: expected dtype `DType::F32`
    /// - `slice134_out1`: expected dtype `DType::F32`
    /// - `slice146_out1`: expected dtype `DType::F32`
    /// - `add57_out1`: expected dtype `DType::F32`
    /// - `add63_out1`: expected dtype `DType::F32`
    /// - `add69_out1`: expected dtype `DType::F32`
    /// - `slice124_out1`: expected dtype `DType::F32`
    /// - `slice136_out1`: expected dtype `DType::F32`
    /// - `slice148_out1`: expected dtype `DType::F32`
    /// - `add58_out1`: expected dtype `DType::F32`
    pub fn forward(
        &self,
        add341_out1: Tensor<3>,
        add342_out1: Tensor<3>,
        add343_out1: Tensor<3>,
        constant320_out1: Tensor<1>,
        constant253_out1: Tensor<1>,
        add54_out1: Tensor<3>,
        add60_out1: Tensor<3>,
        add66_out1: Tensor<3>,
        slice118_out1: Tensor<3>,
        slice130_out1: Tensor<3>,
        slice142_out1: Tensor<3>,
        add339_out1: Tensor<3>,
        add55_out1: Tensor<3>,
        add61_out1: Tensor<3>,
        add67_out1: Tensor<3>,
        slice120_out1: Tensor<3>,
        slice132_out1: Tensor<3>,
        slice144_out1: Tensor<3>,
        add56_out1: Tensor<3>,
        add62_out1: Tensor<3>,
        add68_out1: Tensor<3>,
        slice122_out1: Tensor<3>,
        slice134_out1: Tensor<3>,
        slice146_out1: Tensor<3>,
        add57_out1: Tensor<3>,
        add63_out1: Tensor<3>,
        add69_out1: Tensor<3>,
        slice124_out1: Tensor<3>,
        slice136_out1: Tensor<3>,
        slice148_out1: Tensor<3>,
        add58_out1: Tensor<3>,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>) {
        let constant471_out1 = self.constant471.val();
        let mul247_out1 = constant471_out1.mul(add341_out1.clone());
        let constant472_out1 = self.constant472.val();
        let mul248_out1 = constant472_out1.mul(add342_out1.clone());
        let constant473_out1 = self.constant473.val();
        let mul249_out1 = constant473_out1.mul(add343_out1.clone());
        let sin32_out1 = mul247_out1.sin();
        let sin33_out1 = mul248_out1.sin();
        let sin34_out1 = mul249_out1.sin();
        let pow45_out1 = sin32_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow46_out1 = sin33_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow47_out1 = sin34_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant474_out1 = self.constant474.val();
        let mul250_out1 = constant474_out1.mul(pow45_out1);
        let constant475_out1 = self.constant475.val();
        let mul251_out1 = constant475_out1.mul(pow46_out1);
        let constant476_out1 = self.constant476.val();
        let mul252_out1 = constant476_out1.mul(pow47_out1);
        let add344_out1 = add341_out1.add(mul250_out1);
        let add345_out1 = add342_out1.add(mul251_out1);
        let add346_out1 = add343_out1.add(mul252_out1);
        let conv1d70_out1 = self.conv1d70.forward(add344_out1);
        let conv1d71_out1 = self.conv1d71.forward(add345_out1);
        let conv1d72_out1 = self.conv1d72.forward(add346_out1);
        let reducemean101_out1 = { conv1d70_out1.clone().mean_dim(2usize) };
        let reducemean102_out1 = { conv1d71_out1.clone().mean_dim(2usize) };
        let reducemean103_out1 = { conv1d72_out1.clone().mean_dim(2usize) };
        let sub54_out1 = conv1d70_out1.sub(reducemean101_out1);
        let sub55_out1 = conv1d71_out1.sub(reducemean102_out1);
        let sub56_out1 = conv1d72_out1.sub(reducemean103_out1);
        let mul253_out1 = sub54_out1.clone().mul(sub54_out1.clone());
        let mul254_out1 = sub55_out1.clone().mul(sub55_out1.clone());
        let mul255_out1 = sub56_out1.clone().mul(sub56_out1.clone());
        let reducemean104_out1 = { mul253_out1.mean_dim(2usize) };
        let reducemean105_out1 = { mul254_out1.mean_dim(2usize) };
        let reducemean106_out1 = { mul255_out1.mean_dim(2usize) };
        let add347_out1 = reducemean104_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add348_out1 = reducemean105_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add349_out1 = reducemean106_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt76_out1 = add347_out1.sqrt();
        let sqrt77_out1 = add348_out1.sqrt();
        let sqrt78_out1 = add349_out1.sqrt();
        let div78_out1 = sub54_out1.div(sqrt76_out1);
        let div79_out1 = sub55_out1.div(sqrt77_out1);
        let div80_out1 = sub56_out1.div(sqrt78_out1);
        let mul256_out1 = add54_out1.mul(div78_out1);
        let mul257_out1 = add60_out1.mul(div79_out1);
        let mul258_out1 = add66_out1.mul(div80_out1);
        let add350_out1 = mul256_out1.add(slice118_out1);
        let add351_out1 = mul257_out1.add(slice130_out1);
        let add352_out1 = mul258_out1.add(slice142_out1);
        let constant483_out1 = self.constant483.val();
        let mul259_out1 = constant483_out1.mul(add350_out1.clone());
        let constant484_out1 = self.constant484.val();
        let mul260_out1 = constant484_out1.mul(add351_out1.clone());
        let constant485_out1 = self.constant485.val();
        let mul261_out1 = constant485_out1.mul(add352_out1.clone());
        let sin35_out1 = mul259_out1.sin();
        let sin36_out1 = mul260_out1.sin();
        let sin37_out1 = mul261_out1.sin();
        let pow48_out1 = sin35_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow49_out1 = sin36_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow50_out1 = sin37_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant486_out1 = self.constant486.val();
        let mul262_out1 = constant486_out1.mul(pow48_out1);
        let constant487_out1 = self.constant487.val();
        let mul263_out1 = constant487_out1.mul(pow49_out1);
        let constant488_out1 = self.constant488.val();
        let mul264_out1 = constant488_out1.mul(pow50_out1);
        let add353_out1 = add350_out1.add(mul262_out1);
        let add354_out1 = add351_out1.add(mul263_out1);
        let add355_out1 = add352_out1.add(mul264_out1);
        let conv1d73_out1 = self.conv1d73.forward(add353_out1);
        let conv1d74_out1 = self.conv1d74.forward(add354_out1);
        let conv1d75_out1 = self.conv1d75.forward(add355_out1);
        let add356_out1 = conv1d73_out1.add(add339_out1.clone());
        let add357_out1 = conv1d74_out1.add(add339_out1.clone());
        let add358_out1 = conv1d75_out1.add(add339_out1);
        let reducemean107_out1 = { add356_out1.clone().mean_dim(2usize) };
        let reducemean108_out1 = { add357_out1.clone().mean_dim(2usize) };
        let reducemean109_out1 = { add358_out1.clone().mean_dim(2usize) };
        let sub57_out1 = add356_out1.clone().sub(reducemean107_out1);
        let sub58_out1 = add357_out1.clone().sub(reducemean108_out1);
        let sub59_out1 = add358_out1.clone().sub(reducemean109_out1);
        let mul265_out1 = sub57_out1.clone().mul(sub57_out1.clone());
        let mul266_out1 = sub58_out1.clone().mul(sub58_out1.clone());
        let mul267_out1 = sub59_out1.clone().mul(sub59_out1.clone());
        let reducemean110_out1 = { mul265_out1.mean_dim(2usize) };
        let reducemean111_out1 = { mul266_out1.mean_dim(2usize) };
        let reducemean112_out1 = { mul267_out1.mean_dim(2usize) };
        let add359_out1 = reducemean110_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add360_out1 = reducemean111_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add361_out1 = reducemean112_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt79_out1 = add359_out1.sqrt();
        let sqrt80_out1 = add360_out1.sqrt();
        let sqrt81_out1 = add361_out1.sqrt();
        let div81_out1 = sub57_out1.div(sqrt79_out1);
        let div82_out1 = sub58_out1.div(sqrt80_out1);
        let div83_out1 = sub59_out1.div(sqrt81_out1);
        let mul268_out1 = add55_out1.mul(div81_out1);
        let mul269_out1 = add61_out1.mul(div82_out1);
        let mul270_out1 = add67_out1.mul(div83_out1);
        let add362_out1 = mul268_out1.add(slice120_out1);
        let add363_out1 = mul269_out1.add(slice132_out1);
        let add364_out1 = mul270_out1.add(slice144_out1);
        let constant495_out1 = self.constant495.val();
        let mul271_out1 = constant495_out1.mul(add362_out1.clone());
        let constant496_out1 = self.constant496.val();
        let mul272_out1 = constant496_out1.mul(add363_out1.clone());
        let constant497_out1 = self.constant497.val();
        let mul273_out1 = constant497_out1.mul(add364_out1.clone());
        let sin38_out1 = mul271_out1.sin();
        let sin39_out1 = mul272_out1.sin();
        let sin40_out1 = mul273_out1.sin();
        let pow51_out1 = sin38_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow52_out1 = sin39_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow53_out1 = sin40_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant498_out1 = self.constant498.val();
        let mul274_out1 = constant498_out1.mul(pow51_out1);
        let constant499_out1 = self.constant499.val();
        let mul275_out1 = constant499_out1.mul(pow52_out1);
        let constant500_out1 = self.constant500.val();
        let mul276_out1 = constant500_out1.mul(pow53_out1);
        let add365_out1 = add362_out1.add(mul274_out1);
        let add366_out1 = add363_out1.add(mul275_out1);
        let add367_out1 = add364_out1.add(mul276_out1);
        let conv1d76_out1 = self.conv1d76.forward(add365_out1);
        let conv1d77_out1 = self.conv1d77.forward(add366_out1);
        let conv1d78_out1 = self.conv1d78.forward(add367_out1);
        let reducemean113_out1 = { conv1d76_out1.clone().mean_dim(2usize) };
        let reducemean114_out1 = { conv1d77_out1.clone().mean_dim(2usize) };
        let reducemean115_out1 = { conv1d78_out1.clone().mean_dim(2usize) };
        let sub60_out1 = conv1d76_out1.sub(reducemean113_out1);
        let sub61_out1 = conv1d77_out1.sub(reducemean114_out1);
        let sub62_out1 = conv1d78_out1.sub(reducemean115_out1);
        let mul277_out1 = sub60_out1.clone().mul(sub60_out1.clone());
        let mul278_out1 = sub61_out1.clone().mul(sub61_out1.clone());
        let mul279_out1 = sub62_out1.clone().mul(sub62_out1.clone());
        let reducemean116_out1 = { mul277_out1.mean_dim(2usize) };
        let reducemean117_out1 = { mul278_out1.mean_dim(2usize) };
        let reducemean118_out1 = { mul279_out1.mean_dim(2usize) };
        let add368_out1 = reducemean116_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add369_out1 = reducemean117_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add370_out1 = reducemean118_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt82_out1 = add368_out1.sqrt();
        let sqrt83_out1 = add369_out1.sqrt();
        let sqrt84_out1 = add370_out1.sqrt();
        let div84_out1 = sub60_out1.div(sqrt82_out1);
        let div85_out1 = sub61_out1.div(sqrt83_out1);
        let div86_out1 = sub62_out1.div(sqrt84_out1);
        let mul280_out1 = add56_out1.mul(div84_out1);
        let mul281_out1 = add62_out1.mul(div85_out1);
        let mul282_out1 = add68_out1.mul(div86_out1);
        let add371_out1 = mul280_out1.add(slice122_out1);
        let add372_out1 = mul281_out1.add(slice134_out1);
        let add373_out1 = mul282_out1.add(slice146_out1);
        let constant507_out1 = self.constant507.val();
        let mul283_out1 = constant507_out1.mul(add371_out1.clone());
        let constant508_out1 = self.constant508.val();
        let mul284_out1 = constant508_out1.mul(add372_out1.clone());
        let constant509_out1 = self.constant509.val();
        let mul285_out1 = constant509_out1.mul(add373_out1.clone());
        let sin41_out1 = mul283_out1.sin();
        let sin42_out1 = mul284_out1.sin();
        let sin43_out1 = mul285_out1.sin();
        let pow54_out1 = sin41_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow55_out1 = sin42_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow56_out1 = sin43_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let constant510_out1 = self.constant510.val();
        let mul286_out1 = constant510_out1.mul(pow54_out1);
        let constant511_out1 = self.constant511.val();
        let mul287_out1 = constant511_out1.mul(pow55_out1);
        let constant512_out1 = self.constant512.val();
        let mul288_out1 = constant512_out1.mul(pow56_out1);
        let add374_out1 = add371_out1.add(mul286_out1);
        let add375_out1 = add372_out1.add(mul287_out1);
        let add376_out1 = add373_out1.add(mul288_out1);
        let conv1d79_out1 = self.conv1d79.forward(add374_out1);
        let conv1d80_out1 = self.conv1d80.forward(add375_out1);
        let conv1d81_out1 = self.conv1d81.forward(add376_out1);
        let add377_out1 = conv1d79_out1.add(add356_out1);
        let add378_out1 = conv1d80_out1.add(add357_out1);
        let add379_out1 = conv1d81_out1.add(add358_out1);
        let reducemean119_out1 = { add377_out1.clone().mean_dim(2usize) };
        let reducemean120_out1 = { add378_out1.clone().mean_dim(2usize) };
        let reducemean121_out1 = { add379_out1.clone().mean_dim(2usize) };
        let sub63_out1 = add377_out1.clone().sub(reducemean119_out1);
        let sub64_out1 = add378_out1.clone().sub(reducemean120_out1);
        let sub65_out1 = add379_out1.clone().sub(reducemean121_out1);
        let mul289_out1 = sub63_out1.clone().mul(sub63_out1.clone());
        let mul290_out1 = sub64_out1.clone().mul(sub64_out1.clone());
        let mul291_out1 = sub65_out1.clone().mul(sub65_out1.clone());
        let reducemean122_out1 = { mul289_out1.mean_dim(2usize) };
        let reducemean123_out1 = { mul290_out1.mean_dim(2usize) };
        let reducemean124_out1 = { mul291_out1.mean_dim(2usize) };
        let add380_out1 = reducemean122_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add381_out1 = reducemean123_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add382_out1 = reducemean124_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt85_out1 = add380_out1.sqrt();
        let sqrt86_out1 = add381_out1.sqrt();
        let sqrt87_out1 = add382_out1.sqrt();
        let div87_out1 = sub63_out1.div(sqrt85_out1);
        let div88_out1 = sub64_out1.div(sqrt86_out1);
        let div89_out1 = sub65_out1.div(sqrt87_out1);
        let mul292_out1 = add57_out1.mul(div87_out1);
        let mul293_out1 = add63_out1.mul(div88_out1);
        let mul294_out1 = add69_out1.mul(div89_out1);
        let add383_out1 = mul292_out1.add(slice124_out1);
        let add384_out1 = mul293_out1.add(slice136_out1);
        let add385_out1 = mul294_out1.add(slice148_out1);
        let constant519_out1 = self.constant519.val();
        let mul295_out1 = constant519_out1.mul(add383_out1.clone());
        let constant520_out1 = self.constant520.val();
        let mul296_out1 = constant520_out1.mul(add384_out1.clone());
        let constant521_out1 = self.constant521.val();
        let mul297_out1 = constant521_out1.mul(add385_out1.clone());
        let sin44_out1 = mul295_out1.sin();
        let sin45_out1 = mul296_out1.sin();
        let sin46_out1 = mul297_out1.sin();
        let pow57_out1 = sin44_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow58_out1 = sin45_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow59_out1 = sin46_out1
            .powf((constant320_out1).unsqueeze_dims(&[0isize, 1isize]));
        let constant522_out1 = self.constant522.val();
        let mul298_out1 = constant522_out1.mul(pow57_out1);
        let constant523_out1 = self.constant523.val();
        let mul299_out1 = constant523_out1.mul(pow58_out1);
        let constant524_out1 = self.constant524.val();
        let mul300_out1 = constant524_out1.mul(pow59_out1);
        let add386_out1 = add383_out1.add(mul298_out1);
        let add387_out1 = add384_out1.add(mul299_out1);
        let add388_out1 = add385_out1.add(mul300_out1);
        let conv1d82_out1 = self.conv1d82.forward(add386_out1);
        let conv1d83_out1 = self.conv1d83.forward(add387_out1);
        let conv1d84_out1 = self.conv1d84.forward(add388_out1);
        let reducemean125_out1 = { conv1d82_out1.clone().mean_dim(2usize) };
        let reducemean126_out1 = { conv1d83_out1.clone().mean_dim(2usize) };
        let reducemean127_out1 = { conv1d84_out1.clone().mean_dim(2usize) };
        let sub66_out1 = conv1d82_out1.sub(reducemean125_out1);
        let sub67_out1 = conv1d83_out1.sub(reducemean126_out1);
        let sub68_out1 = conv1d84_out1.sub(reducemean127_out1);
        let mul301_out1 = sub66_out1.clone().mul(sub66_out1.clone());
        let mul302_out1 = sub67_out1.clone().mul(sub67_out1.clone());
        let mul303_out1 = sub68_out1.clone().mul(sub68_out1.clone());
        let reducemean128_out1 = { mul301_out1.mean_dim(2usize) };
        let reducemean129_out1 = { mul302_out1.mean_dim(2usize) };
        let reducemean130_out1 = { mul303_out1.mean_dim(2usize) };
        let add389_out1 = reducemean128_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add390_out1 = reducemean129_out1
            .add((constant253_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let add391_out1 = reducemean130_out1
            .add((constant253_out1).unsqueeze_dims(&[0isize, 1isize]));
        let sqrt88_out1 = add389_out1.sqrt();
        let sqrt89_out1 = add390_out1.sqrt();
        let sqrt90_out1 = add391_out1.sqrt();
        let div90_out1 = sub66_out1.div(sqrt88_out1);
        let div91_out1 = sub67_out1.div(sqrt89_out1);
        let div92_out1 = sub68_out1.div(sqrt90_out1);
        let mul304_out1 = add58_out1.mul(div90_out1);
        (div91_out1, div92_out1, mul304_out1, add377_out1, add378_out1, add379_out1)
    }
}
#[derive(Module, Debug)]
pub struct Submodule4 {
    constant531: burn::module::Param<Tensor<3>>,
    constant532: burn::module::Param<Tensor<3>>,
    constant533: burn::module::Param<Tensor<3>>,
    constant534: burn::module::Param<Tensor<3>>,
    constant535: burn::module::Param<Tensor<3>>,
    constant536: burn::module::Param<Tensor<3>>,
    conv1d85: Conv1d,
    conv1d86: Conv1d,
    conv1d87: Conv1d,
    conv1d88: Conv1d,
    convtranspose1d6: ConvTranspose1d,
    constant547: burn::module::Param<Tensor<1>>,
    constant550: burn::module::Param<Tensor<1>>,
    device: AllocationDevice,
}
impl Submodule4 {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let constant531: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant532: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant533: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant534: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant535: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let constant536: burn::module::Param<Tensor<3>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                3,
            >::zeros([1, 128, 1], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [1, 128, 1].into(),
        );
        let conv1d85 = Conv1dConfig::new(128, 128, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d86 = Conv1dConfig::new(128, 128, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d87 = Conv1dConfig::new(128, 128, 11)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(5, 5))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv1d88 = Conv1dConfig::new(128, 22, 7)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(3, 3))
            .with_dilation(1)
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let convtranspose1d6 = ConvTranspose1dConfig::new([22, 1], 20)
            .with_stride(5)
            .with_padding(0)
            .with_padding_out(0)
            .with_dilation(1)
            .with_groups(1)
            .with_bias(false)
            .init(device);
        let constant547: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::zeros([20], (device, burn::tensor::DType::F32)),
            device.clone(),
            false,
            [20].into(),
        );
        let constant550: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                1,
            >::from_data(
                burn::tensor::TensorData::from([4f64]),
                (device, burn::tensor::DType::F32),
            ),
            device.clone(),
            false,
            [1].into(),
        );
        Self {
            constant531,
            constant532,
            constant533,
            constant534,
            constant535,
            constant536,
            conv1d85,
            conv1d86,
            conv1d87,
            conv1d88,
            convtranspose1d6,
            constant547,
            constant550,
            device: AllocationDevice(device.clone()),
        }
    }
    #[allow(dead_code)]
    fn device(&self) -> &Device {
        &self.device.0
    }
    #[allow(clippy::let_and_return, clippy::approx_constant)]
    /// # Arguments
    /// - `add64_out1`: expected dtype `DType::F32`
    /// - `div91_out1`: expected dtype `DType::F32`
    /// - `add70_out1`: expected dtype `DType::F32`
    /// - `div92_out1`: expected dtype `DType::F32`
    /// - `mul304_out1`: expected dtype `DType::F32`
    /// - `slice126_out1`: expected dtype `DType::F32`
    /// - `slice138_out1`: expected dtype `DType::F32`
    /// - `slice150_out1`: expected dtype `DType::F32`
    /// - `constant320_out1`: expected dtype `DType::F32`
    /// - `add377_out1`: expected dtype `DType::F32`
    /// - `add378_out1`: expected dtype `DType::F32`
    /// - `add379_out1`: expected dtype `DType::F32`
    /// - `constant467_out1`: expected dtype `DType::F32`
    /// - `constant172_out1`: expected dtype `DType::I64`
    /// - `constant174_out1`: expected dtype `DType::I64`
    pub fn forward(
        &self,
        add64_out1: Tensor<3>,
        div91_out1: Tensor<3>,
        add70_out1: Tensor<3>,
        div92_out1: Tensor<3>,
        mul304_out1: Tensor<3>,
        slice126_out1: Tensor<3>,
        slice138_out1: Tensor<3>,
        slice150_out1: Tensor<3>,
        constant320_out1: Tensor<1>,
        add377_out1: Tensor<3>,
        add378_out1: Tensor<3>,
        add379_out1: Tensor<3>,
        constant467_out1: Tensor<1>,
        constant172_out1: Tensor<1, Int>,
        constant174_out1: Tensor<1, Int>,
    ) -> Tensor<1> {
        let mul305_out1 = add64_out1.mul(div91_out1);
        let mul306_out1 = add70_out1.mul(div92_out1);
        let add392_out1 = mul304_out1.add(slice126_out1);
        let add393_out1 = mul305_out1.add(slice138_out1);
        let add394_out1 = mul306_out1.add(slice150_out1);
        let constant531_out1 = self.constant531.val();
        let mul307_out1 = constant531_out1.mul(add392_out1.clone());
        let constant532_out1 = self.constant532.val();
        let mul308_out1 = constant532_out1.mul(add393_out1.clone());
        let constant533_out1 = self.constant533.val();
        let mul309_out1 = constant533_out1.mul(add394_out1.clone());
        let sin47_out1 = mul307_out1.sin();
        let sin48_out1 = mul308_out1.sin();
        let sin49_out1 = mul309_out1.sin();
        let pow60_out1 = sin47_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow61_out1 = sin48_out1
            .powf((constant320_out1.clone()).unsqueeze_dims(&[0isize, 1isize]));
        let pow62_out1 = sin49_out1
            .powf((constant320_out1).unsqueeze_dims(&[0isize, 1isize]));
        let constant534_out1 = self.constant534.val();
        let mul310_out1 = constant534_out1.mul(pow60_out1);
        let constant535_out1 = self.constant535.val();
        let mul311_out1 = constant535_out1.mul(pow61_out1);
        let constant536_out1 = self.constant536.val();
        let mul312_out1 = constant536_out1.mul(pow62_out1);
        let add395_out1 = add392_out1.add(mul310_out1);
        let add396_out1 = add393_out1.add(mul311_out1);
        let add397_out1 = add394_out1.add(mul312_out1);
        let conv1d85_out1 = self.conv1d85.forward(add395_out1);
        let conv1d86_out1 = self.conv1d86.forward(add396_out1);
        let conv1d87_out1 = self.conv1d87.forward(add397_out1);
        let add398_out1 = conv1d85_out1.add(add377_out1);
        let add399_out1 = conv1d86_out1.add(add378_out1);
        let add400_out1 = conv1d87_out1.add(add379_out1);
        let add401_out1 = add398_out1.add(add399_out1);
        let add402_out1 = add401_out1.add(add400_out1);
        let div93_out1 = add402_out1
            .div((constant467_out1).unsqueeze_dims(&[0isize, 1isize]));
        let leakyrelu28_out1 = burn::tensor::activation::leaky_relu(
            div93_out1,
            0.009999999776482582,
        );
        let conv1d88_out1 = self.conv1d88.forward(leakyrelu28_out1);
        let slice164_out1 = conv1d88_out1.clone().slice(s![.., 0..11, ..]);
        let slice165_out1 = conv1d88_out1.slice(s![.., 11.., ..]);
        let exp1_out1 = slice164_out1.exp();
        let sin50_out1 = slice165_out1.sin();
        let cos1_out1 = sin50_out1.clone().cos();
        let sin51_out1 = sin50_out1.sin();
        let mul313_out1 = exp1_out1.clone().mul(cos1_out1);
        let mul314_out1 = exp1_out1.mul(sin51_out1);
        let concat70_out1 = burn::tensor::Tensor::cat(
            [mul313_out1, mul314_out1].into(),
            1,
        );
        let convtranspose1d6_out1 = self.convtranspose1d6.forward(concat70_out1);
        let shape71_out1: [i64; 3] = {
            let axes = &convtranspose1d6_out1.clone().dims()[0..3];
            let mut output = [0i64; 3];
            for i in 0..3 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let squeeze4_out1 = convtranspose1d6_out1.squeeze_dims::<2>(&[1]);
        let slice166_out1: [i64; 1] = shape71_out1[2..3].try_into().unwrap();
        let shape72_out1: [i64; 2] = {
            let axes = &squeeze4_out1.clone().dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let squeeze5_out1 = slice166_out1[0] as i64;
        let gather118_out1 = shape72_out1[0] as i64;
        let slice167_out1: [i64; 0] = shape72_out1[2..2].try_into().unwrap();
        let unsqueeze189_out1 = [squeeze5_out1 as i64];
        let range2_out1 = {
            let (start, limit, delta) = (0i64, gather118_out1, 1i64);
            assert!(delta != 0);
            let n = (((limit as i128 - start as i128) as f64) / delta as f64)
                .ceil()
                .max(0.0) as i64;
            Tensor::arange(0..n, self.device())
                .cast(burn::tensor::DType::I64)
                .mul_scalar(delta)
                .add_scalar(start)
        };
        let constant547_out1 = self.constant547.val();
        let slice168_out1 = constant547_out1.slice(s![0..unsqueeze189_out1[0]]);
        let reshape59_out1 = range2_out1
            .reshape(burn::tensor::ZeroDimPlaceholders([-1, 1]));
        let constant549_out1 = 0.000000000000000000000000000000000000011754944f32;
        let greater3_out1 = slice168_out1.clone().greater_elem(constant549_out1);
        let nonzero1_out1 = greater3_out1
            .argwhere()
            .transpose()
            .cast(burn::tensor::DType::I64);
        let transpose89_out1 = nonzero1_out1.permute([1, 0]);
        let gather119_out1 = {
            let axis_size = squeeze4_out1.clone().dims()[1] as i64;
            let negative = transpose89_out1.clone().clone().lower_elem(0i64);
            let corrected = transpose89_out1.clone().clone() + axis_size;
            let indices = transpose89_out1.clone().mask_where(negative, corrected);
            squeeze4_out1.clone().take::<2, 3>(1, indices)
        };
        let gather120_out1 = {
            let axis_size = slice168_out1.dims()[0] as i64;
            let negative = transpose89_out1.clone().clone().lower_elem(0i64);
            let corrected = transpose89_out1.clone().clone() + axis_size;
            let indices = transpose89_out1.clone().mask_where(negative, corrected);
            slice168_out1.take::<2, 2>(0, indices)
        };
        let add403_out1 = reshape59_out1.clone().add(transpose89_out1.clone());
        let div94_out1 = gather119_out1.div((gather120_out1).unsqueeze_dims(&[0isize]));
        let shape73_out1: [i64; 2] = {
            let axes = &add403_out1.dims()[0..2];
            let mut output = [0i64; 2];
            for i in 0..2 {
                output[i] = axes[i] as i64;
            }
            output
        };
        let concat71_out1: [i64; 2usize] = [&shape73_out1[..], &slice167_out1[..]]
            .concat()
            .try_into()
            .unwrap();
        let equal4_out1 = Tensor::<
            1,
            burn::tensor::Int,
        >::from_data(
                burn::tensor::TensorData::from(&shape73_out1 as &[i64]),
                (self.device(), burn::tensor::DType::I64),
            )
            .equal(constant172_out1);
        let where7_out1 = Tensor::<
            1,
            burn::tensor::Int,
        >::from_data(
                burn::tensor::TensorData::from(&shape73_out1 as &[i64]),
                (self.device(), burn::tensor::DType::I64),
            )
            .mask_where(equal4_out1, constant174_out1);
        let reshape60_out1 = div94_out1
            .reshape(burn::tensor::ZeroDimPlaceholders(concat71_out1));
        let expand4_out1 = {
            let onnx_shape: [i64; 2usize] = TryInto::<
                [i64; 2usize],
            >::try_into(where7_out1.to_data().convert::<i64>().as_slice().unwrap())
                .unwrap();
            let input_dims = reshape59_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..2usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            reshape59_out1.expand(shape)
        };
        let expand5_out1 = {
            let onnx_shape: [i64; 2usize] = TryInto::<
                [i64; 2usize],
            >::try_into(where7_out1.to_data().convert::<i64>().as_slice().unwrap())
                .unwrap();
            let input_dims = transpose89_out1.dims();
            let mut shape = onnx_shape;
            #[allow(clippy::needless_range_loop)]
            for i in 0..2usize {
                let dim_offset = i;
                if shape[dim_offset] == 1 && input_dims[i] > 1 {
                    shape[dim_offset] = input_dims[i] as i64;
                }
            }
            transpose89_out1.expand(shape)
        };
        let unsqueeze190_out1: Tensor<3, Int> = expand4_out1.unsqueeze_dims::<3>(&[-1]);
        let unsqueeze191_out1: Tensor<3, Int> = expand5_out1.unsqueeze_dims::<3>(&[-1]);
        let concat72_out1 = burn::tensor::Tensor::cat(
            [unsqueeze190_out1, unsqueeze191_out1].into(),
            2,
        );
        let scatternd1_out1 = {
            let data_dims = squeeze4_out1.dims();
            let indices_i64 = concat72_out1.cast(burn::tensor::DType::I64);
            let idx_dims = indices_i64.dims();
            let k = idx_dims[3 - 1];
            let mut dim_sizes: alloc::vec::Vec<i64> = alloc::vec::Vec::with_capacity(k);
            for i in 0..k {
                dim_sizes.push(data_dims[0 + i] as i64);
            }
            let mut bcast_shape = [1usize; 3];
            bcast_shape[3 - 1] = k;
            let dims_tensor = Tensor::<
                1,
                Int,
            >::from_data(
                    burn::tensor::TensorData::from(dim_sizes.as_slice()),
                    (self.device(), burn::tensor::DType::I64),
                )
                .reshape(bcast_shape);
            let negative = indices_i64.clone().lower_elem(0i64);
            let corrected = indices_i64.clone() + dims_tensor;
            let indices_norm = indices_i64.mask_where(negative, corrected);
            squeeze4_out1
                .scatter_nd(
                    indices_norm,
                    reshape60_out1,
                    burn::tensor::IndexingUpdateOp::Assign,
                )
        };
        let unsqueeze192_out1: Tensor<3> = scatternd1_out1.unsqueeze_dims::<3>(&[1]);
        let constant550_out1 = self.constant550.val();
        let mul315_out1 = unsqueeze192_out1
            .mul((constant550_out1).unsqueeze_dims(&[0isize, 1isize]));
        let slice169_out1 = mul315_out1.slice(s![.., .., 10..]);
        let slice170_out1 = slice169_out1.slice(s![.., .., 0.. - 10]);
        let gather121_out1 = {
            let sliced = slice170_out1.slice(s![.., 0, ..]);
            sliced.squeeze_dim::<2usize>(1)
        };
        let reshape61_out1 = gather121_out1
            .reshape(burn::tensor::ZeroDimPlaceholders([1, -1]));
        let gather122_out1 = {
            let sliced = reshape61_out1.slice(s![0, ..]);
            sliced.squeeze_dim::<1usize>(0)
        };
        gather122_out1
    }
}

#[derive(Module, Debug)]
pub struct Model {
    submodule1: Submodule1,
    submodule2: Submodule2,
    submodule3: Submodule3,
    submodule4: Submodule4,
    device: AllocationDevice,
}


extern crate std;

impl Default for Model {
    fn default() -> Self {
        Self::from_file(
            "/Users/andrewmartin/.cargo/target/debug/build/audiobot-core-e9ced60a4bd97b18/out/model/kokoro-v1.0.bpk",
            &Default::default(),
        )
    }
}

impl Model {
    /// Load model weights from a burnpack file.
    pub fn from_file<P: AsRef<std::path::Path>>(file: P, device: &Device) -> Self {
        let mut model = Self::new(device);
        let mut store = BurnpackStore::from_file(&file);
        model
            .load_from(&mut store)
            .unwrap_or_else(|e| {
                panic!("Failed to load burnpack file {}: {e}", file.as_ref().display())
            });
        model
    }

    /// Load model weights from in-memory bytes.
    ///
    /// The bytes must be the contents of a `.bpk` file.
    pub fn from_bytes(bytes: Bytes, device: &Device) -> Self {
        let mut model = Self::new(device);
        let mut store = BurnpackStore::from_bytes(Some(bytes));
        model
            .load_from(&mut store)
            .unwrap_or_else(|e| panic!("Failed to load burnpack bytes: {e}"));
        model
    }
}

impl Model {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let submodule1 = Submodule1::new(device);
        let submodule2 = Submodule2::new(device);
        let submodule3 = Submodule3::new(device);
        let submodule4 = Submodule4::new(device);
        Self {
            submodule1,
            submodule2,
            submodule3,
            submodule4,
            device: AllocationDevice(device.clone()),
        }
    }
    #[allow(dead_code)]
    fn device(&self) -> &Device {
        &self.device.0
    }

    #[allow(clippy::let_and_return, clippy::approx_constant)]
    /// # Arguments
    /// - `tokens`: expected dtype `DType::I64`
    /// - `style`: expected dtype `DType::F32`
    /// - `speed`: expected dtype `DType::F32`
    pub fn forward(
        &self,
        tokens: Tensor<2, Int>,
        style: Tensor<2>,
        speed: Tensor<1>,
    ) -> Tensor<1> {
        let (
            slice2_out1,
            gather3_out1,
            linear1_out1,
            linear2_out1,
            linear3_out1,
            linear4_out1,
            linear5_out1,
            linear6_out1,
            linear7_out1,
            linear8_out1,
            linear9_out1,
            linear10_out1,
            linear11_out1,
            linear12_out1,
            linear13_out1,
            linear14_out1,
            linear15_out1,
            linear16_out1,
            linear17_out1,
            linear18_out1,
            linear19_out1,
            linear20_out1,
            linear21_out1,
            linear22_out1,
            linear23_out1,
            linear24_out1,
            linear25_out1,
            linear26_out1,
            linear27_out1,
            linear28_out1,
            linear29_out1,
            linear30_out1,
            linear31_out1,
            linear32_out1,
            linear33_out1,
            linear34_out1,
            linear35_out1,
            linear36_out1,
            linear37_out1,
            linear38_out1,
            linear39_out1,
            linear40_out1,
            linear41_out1,
            linear42_out1,
            linear43_out1,
            linear44_out1,
            linear45_out1,
            linear46_out1,
            linear47_out1,
            linear48_out1,
            linear49_out1,
            linear50_out1,
            linear51_out1,
            linear52_out1,
            linear53_out1,
            linear54_out1,
            linear55_out1,
            transpose1_out1,
            gather1_out1,
            slice1_out1,
        ) = self.submodule1.forward(tokens, style);
        let (
            add341_out1,
            add342_out1,
            add343_out1,
            constant320_out1,
            constant253_out1,
            add54_out1,
            add60_out1,
            add66_out1,
            slice118_out1,
            slice130_out1,
            slice142_out1,
            add339_out1,
            add55_out1,
            add61_out1,
            add67_out1,
            slice120_out1,
            slice132_out1,
            slice144_out1,
            add56_out1,
            add62_out1,
            add68_out1,
            slice122_out1,
            slice134_out1,
            slice146_out1,
            add57_out1,
            add63_out1,
            add69_out1,
            slice124_out1,
            slice136_out1,
            slice148_out1,
            add58_out1,
            add64_out1,
            add70_out1,
            slice126_out1,
            slice138_out1,
            slice150_out1,
            constant467_out1,
            constant172_out1,
            constant174_out1,
        ) = self
            .submodule2
            .forward(
                slice2_out1,
                gather3_out1,
                linear1_out1,
                linear2_out1,
                linear3_out1,
                linear4_out1,
                linear5_out1,
                linear6_out1,
                linear7_out1,
                linear8_out1,
                linear9_out1,
                linear10_out1,
                linear11_out1,
                linear12_out1,
                linear13_out1,
                linear14_out1,
                linear15_out1,
                linear16_out1,
                linear17_out1,
                linear18_out1,
                linear19_out1,
                linear20_out1,
                linear21_out1,
                linear22_out1,
                linear23_out1,
                linear24_out1,
                linear25_out1,
                linear26_out1,
                linear27_out1,
                linear28_out1,
                linear29_out1,
                linear30_out1,
                linear31_out1,
                linear32_out1,
                linear33_out1,
                linear34_out1,
                linear35_out1,
                linear36_out1,
                linear37_out1,
                linear38_out1,
                linear39_out1,
                linear40_out1,
                linear41_out1,
                linear42_out1,
                linear43_out1,
                linear44_out1,
                linear45_out1,
                linear46_out1,
                linear47_out1,
                linear48_out1,
                linear49_out1,
                linear50_out1,
                linear51_out1,
                linear52_out1,
                linear53_out1,
                linear54_out1,
                linear55_out1,
                transpose1_out1,
                gather1_out1,
                slice1_out1,
                speed,
            );
        let (
            div91_out1,
            div92_out1,
            mul304_out1,
            add377_out1,
            add378_out1,
            add379_out1,
        ) = self
            .submodule3
            .forward(
                add341_out1,
                add342_out1,
                add343_out1,
                constant320_out1.clone(),
                constant253_out1,
                add54_out1,
                add60_out1,
                add66_out1,
                slice118_out1,
                slice130_out1,
                slice142_out1,
                add339_out1,
                add55_out1,
                add61_out1,
                add67_out1,
                slice120_out1,
                slice132_out1,
                slice144_out1,
                add56_out1,
                add62_out1,
                add68_out1,
                slice122_out1,
                slice134_out1,
                slice146_out1,
                add57_out1,
                add63_out1,
                add69_out1,
                slice124_out1,
                slice136_out1,
                slice148_out1,
                add58_out1,
            );
        let gather122_out1 = self
            .submodule4
            .forward(
                add64_out1,
                div91_out1,
                add70_out1,
                div92_out1,
                mul304_out1,
                slice126_out1,
                slice138_out1,
                slice150_out1,
                constant320_out1,
                add377_out1,
                add378_out1,
                add379_out1,
                constant467_out1,
                constant172_out1,
                constant174_out1,
            );
        gather122_out1
    }
}
