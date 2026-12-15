use learn_operators::signature::{Input, Signature};

#[test]
fn binds_artifact_order_and_names_the_refused_query_coordinate() {
    let inputs = [
        Input {
            name: "speed",
            lower: 1.0,
            upper: 2.0,
        },
        Input {
            name: "current",
            lower: 2.0,
            upper: 4.0,
        },
    ];
    let signature = Signature {
        inputs: &inputs,
        outputs: &["torque", "loss"],
    };
    assert!(signature.bind(&inputs, &["torque", "loss"]).is_ok());
    assert!(
        signature
            .bind(&inputs, &["loss", "torque"])
            .unwrap_err()
            .contains("torque")
    );
    assert!(
        signature
            .check_query(&["speed", "current"], &[2.0, 4.0])
            .is_ok()
    );
    assert!(
        signature
            .check_query(&["speed", "current"], &[1.0, 4.5])
            .unwrap_err()
            .contains("current")
    );
    assert!(
        signature
            .check_query(&["current", "speed"], &[2.0, 2.0])
            .is_err()
    );
}
