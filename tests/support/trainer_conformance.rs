use integers::{
    Tensor,
    nn::training::{TrainableModel, Trainer, TrainingCheckpoint},
};
use std::{path::PathBuf, time::Duration};

/// Reusable P/B/disk-resume check for model factories in examples and tests.
#[allow(clippy::too_many_arguments)]
pub fn assert_trainer_conformance<M, Build, PrepareFactory, Prepare, Reset, Capture, Restore>(
    case: &str,
    build: Build,
    order: &[usize],
    labels: &[usize],
    batch_size: usize,
    learning_rate_shift: u32,
    make_prepare: PrepareFactory,
    reset_external_state: Reset,
    capture_external_state: Capture,
    restore_external_state: Restore,
) where
    M: TrainableModel,
    Build: Fn() -> M,
    PrepareFactory: Fn() -> Prepare,
    Prepare: FnMut(&[usize]) -> Tensor,
    Reset: Fn(),
    Capture: Fn() -> Vec<u8>,
    Restore: Fn(&[u8]) -> Result<(), String>,
{
    let package_state = |external: Vec<u8>| {
        let mut writer = integers::checkpoint::Writer::default();
        writer.bytes(&external);
        writer.u64(order.len() as u64);
        for &row in order {
            writer.u64(row as u64);
        }
        writer.0
    };
    let restore_state = |bytes: &[u8]| -> Result<(), String> {
        let mut reader = integers::checkpoint::Reader::new(bytes);
        let external = reader.blob().map_err(|error| error.to_string())?;
        let count = usize::try_from(reader.u64()?).map_err(|error| error.to_string())?;
        if count != order.len() {
            return Err("sampler order length mismatch".into());
        }
        for &row in order {
            if usize::try_from(reader.u64()?).map_err(|error| error.to_string())? != row {
                return Err("sampler order mismatch".into());
            }
        }
        reader.finish().map_err(|error| error.to_string())?;
        restore_external_state(external)
    };

    reset_external_state();
    let mut uninterrupted = build();
    let mut prepare = make_prepare();
    let baseline = Trainer::new(batch_size, None, true)
        .fit_epochs(
            &mut uninterrupted,
            0,
            2,
            order,
            labels,
            learning_rate_shift,
            &mut prepare,
            |_, _, report| {
                assert!(
                    !report.layer_ns.is_empty(),
                    "{case}: missing profile entries"
                );
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(baseline.epochs_completed, 2, "{case}");
    let expected_model = uninterrupted.save_training_state().unwrap();
    let expected_external = capture_external_state();

    reset_external_state();
    let mut stopped_model = build();
    let mut prepare = make_prepare();
    let mut stopped_checkpoint = None;
    let stopped = Trainer::new(batch_size, Some(Duration::ZERO), true)
        .fit_epochs(
            &mut stopped_model,
            0,
            2,
            order,
            labels,
            learning_rate_shift,
            &mut prepare,
            |model, next_epoch, report| {
                assert!(
                    !report.layer_ns.is_empty(),
                    "{case}: missing budget profile"
                );
                stopped_checkpoint = Some(TrainingCheckpoint::capture(
                    model,
                    next_epoch,
                    package_state(capture_external_state()),
                )?);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(stopped.epochs_completed, 1, "{case}");
    assert_eq!(stopped.next_epoch, 1, "{case}");
    assert!(stopped.budget_exhausted, "{case}");

    let path: PathBuf = std::env::temp_dir().join(format!(
        "integers-shared-trainer-conformance-{}-{case}.bin",
        std::process::id()
    ));
    let checkpoint = stopped_checkpoint.expect("epoch callback must capture checkpoint");
    let config = format!("trainer-conformance-v1|{case}");
    checkpoint.save(&path, &config).unwrap();
    let checkpoint = TrainingCheckpoint::load(&path, &config).unwrap();

    reset_external_state();
    let mut resumed = build();
    checkpoint.restore(&mut resumed).unwrap();
    restore_state(&checkpoint.sampler_state).unwrap();
    let mut prepare = make_prepare();
    let resumed_fit = Trainer::new(batch_size, None, true)
        .fit_epochs(
            &mut resumed,
            checkpoint.next_epoch,
            2,
            order,
            labels,
            learning_rate_shift,
            &mut prepare,
            |_, _, report| {
                assert!(
                    !report.layer_ns.is_empty(),
                    "{case}: missing resumed profile"
                );
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(resumed_fit.epochs_completed, 1, "{case}");
    assert_eq!(
        resumed.save_training_state().unwrap(),
        expected_model,
        "{case}"
    );
    assert_eq!(capture_external_state(), expected_external, "{case}");
    std::fs::remove_file(path).unwrap();
}
