use super::*;
use crate::onnx::UNSUPPORTED_DEVICE_DOOR;
use tract_onnx::pb::tensor_shape_proto::{Dimension, dimension};
use tract_onnx::pb::{
    GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorShapeProto, TypeProto,
    ValueInfoProto, tensor_proto::DataType, type_proto,
};
use tract_onnx::prelude::Framework;

fn typed(name: &str, shape: &[i64]) -> ValueInfoProto {
    let dim = shape
        .iter()
        .map(|&n| Dimension {
            value: Some(dimension::Value::DimValue(n)),
            ..Dimension::default()
        })
        .collect();
    ValueInfoProto {
        name: name.to_owned(),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: DataType::Float as i32,
                shape: Some(TensorShapeProto { dim }),
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    }
}

/// Minimal `y = x + x` ONNX model of declared tensor `shape` standing in for a field or torque artifact.
fn add_self_model(shape: &[i64]) -> InferenceModel {
    let proto = ModelProto {
        ir_version: 7,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["x".into(), "x".into()],
                output: vec!["y".into()],
                op_type: "Add".into(),
                ..NodeProto::default()
            }],
            input: vec![typed("x", shape)],
            output: vec![typed("y", shape)],
            ..GraphProto::default()
        }),
        ..ModelProto::default()
    };
    tract_onnx::onnx().model_for_proto_model(&proto).unwrap()
}

fn sample_spec(device: &str) -> FieldLegSpec {
    FieldLegSpec {
        envelope: vec![
            EnvelopeBound {
                name: "rotor_outer_radius_m".to_owned(),
                lower: 0.040,
                upper: 0.060,
            },
            EnvelopeBound {
                name: "current_rms_a".to_owned(),
                lower: 10.0,
                upper: 200.0,
            },
        ],
        field_input_shapes: vec![vec![1, 2, 2]],
        torque_input_shapes: vec![vec![1, 2]],
        device: device.to_owned(),
    }
}

#[test]
fn in_envelope_design_evaluates_both_field_raster_and_torque_artifacts() {
    let spec = sample_spec("cpu");
    let leg =
        LearnedFieldLeg::from_models(add_self_model(&[1, 2, 2]), add_self_model(&[1, 2]), &spec)
            .unwrap();
    assert_eq!(leg.device(), InferenceDevice::Cpu);

    let result = leg
        .evaluate(
            &["rotor_outer_radius_m", "current_rms_a"],
            &[0.050, 120.0],
            &[&[0.25_f32, -0.5, 0.75, 1.0]],
            &[&[12.5_f32, 0.5]],
        )
        .unwrap();
    assert_eq!(result.field_shapes, vec![vec![1, 2, 2]]);
    assert_eq!(result.field_outputs, vec![vec![0.5_f32, -1.0, 1.5, 2.0]]);
    assert_eq!(result.torque_shapes, vec![vec![1, 2]]);
    assert_eq!(result.torque_outputs, vec![vec![25.0_f32, 1.0]]);
}

#[test]
fn out_of_envelope_or_misordered_design_refuses_before_inference() {
    let spec = sample_spec("cpu");
    let leg =
        LearnedFieldLeg::from_models(add_self_model(&[1, 2, 2]), add_self_model(&[1, 2]), &spec)
            .unwrap();

    // Even with deliberately empty tensor inputs, envelope refusal fires first naming the coordinate and bounds.
    let err = leg
        .evaluate(
            &["rotor_outer_radius_m", "current_rms_a"],
            &[0.075, 120.0],
            &[],
            &[],
        )
        .unwrap_err();
    match err {
        FieldLegError::Envelope(msg) => {
            assert!(msg.contains("rotor_outer_radius_m"), "{msg}");
            assert!(msg.contains("0.04") && msg.contains("0.06"), "{msg}");
        }
        other => panic!("expected Envelope refusal, got {other:?}"),
    }

    let wrong_order = leg
        .evaluate(
            &["current_rms_a", "rotor_outer_radius_m"],
            &[120.0, 0.050],
            &[],
            &[],
        )
        .unwrap_err();
    assert!(matches!(wrong_order, FieldLegError::Envelope(_)));
}

#[test]
fn non_cpu_device_and_invalid_envelope_are_refused_by_name() {
    let gpu_err = LearnedFieldLeg::from_models(
        add_self_model(&[1, 2, 2]),
        add_self_model(&[1, 2]),
        &sample_spec("openvino"),
    )
    .unwrap_err();
    match gpu_err {
        FieldLegError::Field(LearnedError::UnsupportedDevice { device, door }) => {
            assert_eq!(device, "openvino");
            assert_eq!(door, UNSUPPORTED_DEVICE_DOOR);
        }
        other => panic!("expected UnsupportedDevice, got {other:?}"),
    }

    let mut inverted = sample_spec("cpu");
    inverted.envelope[0].lower = 0.080;
    let inv_err = LearnedFieldLeg::from_models(
        add_self_model(&[1, 2, 2]),
        add_self_model(&[1, 2]),
        &inverted,
    )
    .unwrap_err();
    assert!(matches!(inv_err, FieldLegError::Envelope(_)));
}
