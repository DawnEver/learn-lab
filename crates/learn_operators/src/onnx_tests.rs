use super::*;
use tract_onnx::pb::tensor_shape_proto::{Dimension, dimension};
use tract_onnx::pb::{GraphProto, ModelProto, NodeProto, OperatorSetIdProto, ValueInfoProto};
use tract_onnx::pb::{TensorShapeProto, TypeProto, tensor_proto::DataType, type_proto};
use tract_onnx::prelude::Framework;

/// A graph value carrying the tensor type and shape the ONNX proto requires of a graph input.
fn typed(name: &str, elem_type: DataType, shape: &[i64]) -> ValueInfoProto {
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
                elem_type: elem_type as i32,
                shape: Some(TensorShapeProto { dim }),
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    }
}

/// A one-node ONNX graph `y = x + x` (a learned operator's stand-in with a known answer).
fn doubling() -> InferenceModel {
    doubling_of(DataType::Float)
}

/// `y = x + x` over a `[2, 3]` input the graph declares as `elem_type`.
fn doubling_of(elem_type: DataType) -> InferenceModel {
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
            input: vec![typed("x", elem_type, &[2, 3])],
            output: vec![typed("y", elem_type, &[2, 3])],
            ..GraphProto::default()
        }),
        ..ModelProto::default()
    };
    tract_onnx::onnx().model_for_proto_model(&proto).unwrap()
}

#[test]
fn a_learned_operator_infers_its_declared_shape() {
    let operator = LearnedOperator::from_model(doubling(), &[vec![2, 3]]).unwrap();
    assert_eq!(operator.output_shapes(), &[vec![2, 3]]);
    let out = operator.run(&[&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]).unwrap();
    assert_eq!(out, vec![vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0]]);
}

#[test]
fn an_input_of_the_wrong_size_is_refused_by_name() {
    let operator = LearnedOperator::from_model(doubling(), &[vec![2, 3]]).unwrap();
    let err = operator.run(&[&[1.0, 2.0]]).unwrap_err();
    assert!(matches!(err, LearnedError::Shape { .. }), "{err}");
    let err = operator.run(&[]).unwrap_err();
    assert!(matches!(err, LearnedError::Shape { .. }), "{err}");
}

#[test]
fn bytes_that_are_not_onnx_are_refused_by_name() {
    let err = LearnedOperator::from_bytes(b"not an onnx model", &[vec![1]]).unwrap_err();
    assert!(matches!(err, LearnedError::NotOnnx(_)), "{err}");
}

#[test]
fn a_missing_artifact_refusal_names_its_path() {
    let err = LearnedError::Missing {
        path: "no/such/learned_operator.onnx".into(),
        why: "not found".to_owned(),
    };
    assert!(err.to_string().contains("learned_operator.onnx"), "{err}");
}

/// A one-node graph whose op tract does not implement.
fn unimplemented_op() -> InferenceModel {
    let proto = ModelProto {
        ir_version: 7,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["x".into()],
                output: vec!["y".into()],
                op_type: "NoSuchOp".into(),
                ..NodeProto::default()
            }],
            input: vec![typed("x", DataType::Float, &[2])],
            output: vec![typed("y", DataType::Float, &[2])],
            ..GraphProto::default()
        }),
        ..ModelProto::default()
    };
    tract_onnx::onnx().model_for_proto_model(&proto).unwrap()
}

#[test]
fn an_op_tract_lacks_is_refused_unsupported_naming_the_op() {
    let err = LearnedOperator::from_model(unimplemented_op(), &[vec![2]]).unwrap_err();
    match &err {
        LearnedError::UnsupportedOp { op, door } => {
            assert_eq!(op, "NoSuchOp");
            assert!(door.contains("ort"), "{door}");
        }
        other => panic!("expected UnsupportedOp, got {other}"),
    }
    assert!(err.to_string().contains("NoSuchOp"), "{err}");
}

#[test]
fn an_input_the_graph_declares_other_than_f32_is_refused_by_name() {
    let err =
        LearnedOperator::from_model(doubling_of(DataType::Double), &[vec![2, 3]]).unwrap_err();
    assert!(matches!(err, LearnedError::Dtype { .. }), "{err}");
    assert!(err.to_string().contains("F64"), "{err}");
}

#[test]
fn named_device_selection_admits_cpu_and_refuses_other_devices_unsupported() {
    assert_eq!(InferenceDevice::parse("cpu").unwrap(), InferenceDevice::Cpu);
    assert_eq!(InferenceDevice::parse("CPU").unwrap(), InferenceDevice::Cpu);
    assert_eq!(InferenceDevice::Cpu.as_str(), "cpu");

    let op = LearnedOperator::from_model(doubling(), &[vec![2, 3]]).unwrap();
    assert_eq!(op.device(), InferenceDevice::Cpu);

    for foreign in ["gpu", "cuda", "openvino", "npu"] {
        let err =
            LearnedOperator::from_bytes_on_device(b"not-checked", &[vec![1]], foreign).unwrap_err();
        match &err {
            LearnedError::UnsupportedDevice { device, door } => {
                assert_eq!(device, foreign);
                assert!(door.contains("cpu"), "{door}");
                assert!(door.contains("openvino"), "{door}");
            }
            other => panic!("expected UnsupportedDevice for {foreign}, got {other}"),
        }
        assert!(err.to_string().contains("UNSUPPORTED"), "{err}");
    }
}
