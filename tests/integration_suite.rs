// Copyright (C) 2026 CRV Science Network (https://crvscience.com)
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://gnu.org>.

#![forbid(unsafe_code)]

use neurospace_lab::datasets::DatasetId;
use neurospace_lab::engine::{
    stdp_trace_delta, ConnectomeLaminarAudit, NeuralSpaceSim, NeuronRole, OptoClamp,
    M7_LIF_DT_PASS,
};
use neurospace_lab::gui::{
    build_palette_entries, search_palette_entries, NeuroSpaceApp, PaletteAction, ProbeTool,
};
use neurospace_lab::icon::app_egui_icon;
use neurospace_lab::models::{ModelArch, OutputGoal, RenderMode};
use neurospace_lab::persistence::{LabStore, WorksetEnvelope};
use neurospace_lab::renderer_3d::{classify_neuron_zone, cubic_bezier_3d, OrbitCamera3D};

#[test]
fn all_fifteen_models_including_cortex_grey_matter_step_cleanly() {
    assert_eq!(ModelArch::ALL.len(), 15);
    for arch in ModelArch::ALL {
        let mut sim = NeuralSpaceSim::new(arch, DatasetId::D4PlantSpecies, 101);
        sim.params.plasticity_growth = 0.75;
        assert!(!sim.neurons.is_empty());
        assert!(!sim.synapses.is_empty());

        // Verify sparse flow sampling caps active tracers calmly
        let sampled_count = sim.synapses.iter().filter(|s| s.sampled_tracer).count();
        assert!(sampled_count <= 22);

        if arch == ModelArch::M13CerebralCortexGreyMatter {
            assert!(sim.neurons.iter().any(|n| n.role == NeuronRole::PyramidalL23));
            assert!(sim.neurons.iter().any(|n| n.role == NeuronRole::SpinyStellateL4));
            assert!(sim.neurons.iter().any(|n| n.role == NeuronRole::ThickPyramidalL5));
            assert!(sim.neurons.iter().any(|n| n.role == NeuronRole::CorticothalamicL6));
        }

        for _ in 0..95 {
            sim.step_simulation();
        }
        let sampled_after = sim.synapses.iter().filter(|s| s.sampled_tracer).count();
        assert!(sampled_after <= 22);
        assert!(sim.current_loss.is_finite());
        assert!(sim.primary_metric >= 0.0 && sim.primary_metric <= 100.0);
    }
}

#[test]
fn all_seven_datasets_generate_and_evaluate() {
    for ds in DatasetId::ALL {
        let mut sim = NeuralSpaceSim::new(ModelArch::M13CerebralCortexGreyMatter, ds, 2026);
        assert_eq!(sim.input_ids.len(), ds.input_dim());
        assert_eq!(sim.output_ids.len(), ds.output_dim());
        for _ in 0..16 {
            sim.step_simulation();
        }
        assert_eq!(sim.last_prediction.len(), ds.output_dim());
    }
}

#[test]
fn dataset_lock_and_model_lock_populate_comparison_ledger() {
    let mut sim = NeuralSpaceSim::new(ModelArch::M1PerceptronMlp, DatasetId::D5HomeMarketValue, 77);
    sim.dataset_locked = true;
    sim.step_simulation();
    sim.select_dataset(DatasetId::D1ImageClassification, 77);
    assert_eq!(sim.dataset_id, DatasetId::D5HomeMarketValue);

    sim.select_model(ModelArch::M13CerebralCortexGreyMatter);
    assert_eq!(sim.model, ModelArch::M13CerebralCortexGreyMatter);
    assert_eq!(sim.comparison_ledger.len(), 1);

    sim.dataset_locked = false;
    sim.model_locked = true;
    sim.step_simulation();
    sim.select_dataset(DatasetId::D6RoboticsNavigation, 77);
    assert_eq!(sim.dataset_id, DatasetId::D6RoboticsNavigation);
    assert_eq!(sim.comparison_ledger.len(), 2);
}

#[test]
fn sqlite_wal_and_sha256_workset_roundtrip() {
    let store = LabStore::open_in_memory().expect("in-memory sqlite");
    let mut sim = NeuralSpaceSim::new(
        ModelArch::M13CerebralCortexGreyMatter,
        DatasetId::D7MolecularProperties,
        99,
    );
    sim.goal = OutputGoal::MetabolicBioEconomy;
    for _ in 0..12 {
        sim.step_simulation();
    }
    let env = WorksetEnvelope::from_sim(&sim, RenderMode::HistologicalGreyMatter3D, 1.0);
    assert!(env.verify_digest());

    store.save_slot("slot_cortex", &env).expect("save slot");
    let loaded = store
        .load_slot("slot_cortex")
        .expect("query slot")
        .expect("present");
    assert!(loaded.verify_digest());
    assert_eq!(loaded.model, ModelArch::M13CerebralCortexGreyMatter);
    assert_eq!(loaded.dataset, DatasetId::D7MolecularProperties);
}


#[test]
fn interactive_ablation_tract_severing_and_optogenetic_clamping_work() {
    use neurospace_lab::engine::OptoClamp;
    let mut sim = NeuralSpaceSim::new(ModelArch::M13CerebralCortexGreyMatter, DatasetId::D4PlantSpecies, 2026);
    for _ in 0..20 {
        sim.step_simulation();
    }
    let severed = sim.sever_feedback_tracts();
    assert!(severed > 0);
    assert_eq!(sim.severed_count(), severed);

    let killed = sim.induce_focal_stroke();
    assert!(killed > 0);
    assert_eq!(sim.ablated_count(), killed);

    // Clamp a surviving hidden soma with ChR2 excitation
    let alive_idx = sim
        .neurons
        .iter()
        .position(|n| !n.ablated && n.layer >= 1)
        .expect("surviving soma");
    sim.set_neuron_clamp(alive_idx, OptoClamp::ChR2Excite);
    sim.step_simulation();
    assert!((sim.neurons[alive_idx].activation - sim.opto_clamp_drive).abs() < 1e-4);

    sim.heal_all_interventions();
    assert_eq!(sim.ablated_count(), 0);
    assert_eq!(sim.severed_count(), 0);
    assert_eq!(sim.clamped_count(), 0);
}

#[test]
fn m14_frontier_llm_top2_moe_gating_and_zone_isolation() {
    let mut sim = NeuralSpaceSim::new(
        ModelArch::M14FrontierLlmMoe,
        DatasetId::D7MolecularProperties,
        2026,
    );
    assert!(sim.neurons.iter().any(|n| n.role == NeuronRole::MoeRouter));
    assert!(!sim.neurons.iter().any(|n| n.role == NeuronRole::GeneratorUnit));

    let (_, l1_label, _) = classify_neuron_zone(ModelArch::M14FrontierLlmMoe, 1, NeuronRole::ExcitatoryHidden);
    let (_, l2_label, _) = classify_neuron_zone(ModelArch::M14FrontierLlmMoe, 2, NeuronRole::MoeRouter);
    let (_, l3_label, _) = classify_neuron_zone(ModelArch::M14FrontierLlmMoe, 3, NeuronRole::ExcitatoryHidden);
    assert_eq!(l1_label, "CAUSAL GQA + KV CACHE");
    assert_eq!(l2_label, "TOP-2 MoE ROUTER");
    assert_eq!(l3_label, "SwiGLU EXPERTS");

    // Preserve M4MinimaxGan's GENERATOR MANIFOLD zone name
    let (_, gan_label, _) = classify_neuron_zone(ModelArch::M4MinimaxGan, 1, NeuronRole::GeneratorUnit);
    assert_eq!(gan_label, "GENERATOR MANIFOLD");

    for _ in 0..10 {
        sim.step_simulation();
    }
    let feats = sim.active_sample.features.clone();
    let _ = sim.forward_sample(&feats, false);

    let active_experts = sim.moe_expert_gates.iter().filter(|&&g| g > 0.0).count();
    let inactive_experts = sim.moe_expert_gates.iter().filter(|&&g| g == 0.0).count();
    let gate_sum: f32 = sim.moe_expert_gates.iter().sum();
    assert_eq!(active_experts, 2);
    assert_eq!(inactive_experts, 2);
    assert!((gate_sum - 1.0).abs() < 1e-4);

    // Confirm inactive Layer-3 quadrant experts are suppressed to 0.0 activation
    for n in &sim.neurons {
        if n.layer == 3 && !n.ablated && n.opto_clamp == OptoClamp::None {
            let q = (if n.rest_pos.y >= 0.0 { 0 } else { 2 })
                + (if n.rest_pos.z >= 0.0 { 0 } else { 1 });
            if sim.moe_expert_gates[q] == 0.0 {
                assert_eq!(n.activation, 0.0);
            }
        }
    }
}

#[test]
fn m14_frontier_llm_masks_ablated_and_severed_quadrants_from_moe_routing() {
    let quadrant_of = |y: f32, z: f32| -> usize {
        (if y >= 0.0 { 0 } else { 2 }) + (if z >= 0.0 { 0 } else { 1 })
    };

    // Case 1: Q1, Q2, Q3 ablated; Q0 has negative router logit -> sole living Q0 gets gate 1.0
    let mut sim_ablate = NeuralSpaceSim::new(
        ModelArch::M14FrontierLlmMoe,
        DatasetId::D4PlantSpecies,
        123,
    );
    for n in &mut sim_ablate.neurons {
        if n.layer == 2 {
            n.bias = 1.0;
        } else if n.layer == 3 && quadrant_of(n.rest_pos.y, n.rest_pos.z) != 0 {
            n.ablated = true;
        }
    }
    for syn in &mut sim_ablate.synapses {
        if sim_ablate.neurons[syn.from].layer == 2
            && sim_ablate.neurons[syn.to].layer == 3
            && quadrant_of(
                sim_ablate.neurons[syn.to].rest_pos.y,
                sim_ablate.neurons[syn.to].rest_pos.z,
            ) == 0
        {
            syn.weight = -2.0;
        }
    }
    let feats = sim_ablate.active_sample.features.clone();
    let _ = sim_ablate.forward_sample(&feats, false);
    assert_eq!(sim_ablate.moe_expert_gates, [1.0, 0.0, 0.0, 0.0]);

    // Case 2: L2->L3 tracts severed to Q1, Q2, Q3; Q0 negative logit -> Q0 gets 1.0
    let mut sim_sever = NeuralSpaceSim::new(
        ModelArch::M14FrontierLlmMoe,
        DatasetId::D4PlantSpecies,
        123,
    );
    for n in &mut sim_sever.neurons {
        if n.layer == 2 {
            n.bias = 1.0;
        }
    }
    for syn in &mut sim_sever.synapses {
        if sim_sever.neurons[syn.from].layer == 2 && sim_sever.neurons[syn.to].layer == 3 {
            let q = quadrant_of(
                sim_sever.neurons[syn.to].rest_pos.y,
                sim_sever.neurons[syn.to].rest_pos.z,
            );
            if q == 0 {
                syn.weight = -2.0;
            } else {
                syn.severed = true;
            }
        }
    }
    let feats_sever = sim_sever.active_sample.features.clone();
    let _ = sim_sever.forward_sample(&feats_sever, false);
    assert_eq!(sim_sever.moe_expert_gates, [1.0, 0.0, 0.0, 0.0]);

    // Case 3: Two active quadrants (Q0, Q2) with negative logits; Q1/Q3 dead -> Top-2 strictly in {Q0, Q2}
    let mut sim_two = NeuralSpaceSim::new(
        ModelArch::M14FrontierLlmMoe,
        DatasetId::D4PlantSpecies,
        123,
    );
    for n in &mut sim_two.neurons {
        if n.layer == 2 {
            n.bias = 1.0;
        } else if n.layer == 3 {
            let q = quadrant_of(n.rest_pos.y, n.rest_pos.z);
            if q == 1 || q == 3 {
                n.ablated = true;
            }
        }
    }
    for syn in &mut sim_two.synapses {
        if sim_two.neurons[syn.from].layer == 2 && sim_two.neurons[syn.to].layer == 3 {
            let q = quadrant_of(
                sim_two.neurons[syn.to].rest_pos.y,
                sim_two.neurons[syn.to].rest_pos.z,
            );
            if q == 0 {
                syn.weight = -1.5;
            } else if q == 2 {
                syn.weight = -2.5;
            }
        }
    }
    let feats_two = sim_two.active_sample.features.clone();
    let _ = sim_two.forward_sample(&feats_two, false);
    assert_eq!(sim_two.moe_expert_gates[1], 0.0);
    assert_eq!(sim_two.moe_expert_gates[3], 0.0);
    assert!(sim_two.moe_expert_gates[0] > 0.0 && sim_two.moe_expert_gates[2] > 0.0);
    assert!(((sim_two.moe_expert_gates[0] + sim_two.moe_expert_gates[2]) - 1.0).abs() < 1e-5);

    // Case 4: All 4 quadrants ablated -> gates = [0.0; 4]
    let mut sim_none = sim_ablate;
    for n in &mut sim_none.neurons {
        if n.layer == 3 {
            n.ablated = true;
        }
    }
    let _ = sim_none.forward_sample(&feats, false);
    assert_eq!(sim_none.moe_expert_gates, [0.0; 4]);
}

#[test]
fn m3_sparse_transformer_attention_competition_suppresses_weak_keys() {
    let mut sim = NeuralSpaceSim::new(
        ModelArch::M3SparseTransformer,
        DatasetId::D4PlantSpecies,
        2026,
    );
    for _ in 0..10 {
        sim.step_simulation();
    }
    let feats = sim.active_sample.features.clone();
    let _ = sim.forward_sample(&feats, false);

    assert!(!sim.attn_weights.is_empty());
    assert!(sim.attn_max_weight > 0.0);
    assert!(sim.attn_suppressed_frac > 0.0 && sim.attn_suppressed_frac < 1.0);
    let zero_l1 = sim
        .neurons
        .iter()
        .filter(|n| n.layer == 1 && !n.ablated && n.activation == 0.0)
        .count();
    assert!(zero_l1 > 0);
}

#[test]
fn m10_predictive_coding_error_subtraction_and_feedback_sever() {
    let mut sim = NeuralSpaceSim::new(
        ModelArch::M10PredictiveCoding,
        DatasetId::D4PlantSpecies,
        2026,
    );
    for _ in 0..12 {
        sim.step_simulation();
    }
    let feats = sim.active_sample.features.clone();
    let _ = sim.forward_sample(&feats, false);
    assert!(sim.pc_mean_free_energy.is_finite());
    assert!(sim.pc_mean_free_energy > 0.0);

    let severed = sim.sever_feedback_tracts();
    assert!(severed > 0);
    let _ = sim.forward_sample(&feats, false);
    assert!(sim.pc_mean_free_energy.is_finite());
}

#[test]
fn workset_envelope_serializes_exact_network_and_keeps_legacy_compat() {
    let mut sim = NeuralSpaceSim::new(
        ModelArch::M13CerebralCortexGreyMatter,
        DatasetId::D4PlantSpecies,
        2026,
    );
    for _ in 0..30 {
        sim.step_simulation();
    }
    let target_n = sim
        .neurons
        .iter()
        .position(|n| !n.ablated && n.layer >= 1)
        .expect("hidden neuron");
    let clamp_n = sim
        .neurons
        .iter()
        .enumerate()
        .find(|&(i, n)| i != target_n && !n.ablated && n.layer >= 1)
        .map(|(i, _)| i)
        .expect("second hidden neuron");
    sim.toggle_ablate_neuron(target_n);
    sim.set_neuron_clamp(clamp_n, OptoClamp::ChR2Excite);
    sim.sever_feedback_tracts();
    sim.induce_focal_stroke();
    sim.opto_clamp_drive = 1.65;
    sim.synapses[0].weight = 1.777;
    assert!(!sim.lesion_events.is_empty());

    let env = WorksetEnvelope::from_sim(&sim, RenderMode::HistologicalGreyMatter3D, 0.85);
    assert!(env.verify_digest());
    assert_eq!(env.neurons.len(), sim.neurons.len());
    assert_eq!(env.synapses.len(), sim.synapses.len());
    assert!(!env.loss_history.is_empty());
    assert!(!env.metric_history.is_empty());
    assert_eq!(env.lesion_events, sim.lesion_events);
    assert_eq!(env.opto_clamp_drive, Some(sim.opto_clamp_drive));
    assert_eq!(env.metabolic_flux, Some(sim.metabolic_flux));
    assert_eq!(env.adversarial_margin, Some(sim.adversarial_margin));
    assert_eq!(env.last_prediction, sim.last_prediction);

    // File roundtrip + SQLite LabStore roundtrip
    let tmp_path = std::env::temp_dir().join("neurospace_test_workset.neuroworkset.json");
    env.save_to_file(&tmp_path).expect("save file");
    let loaded_file = WorksetEnvelope::load_from_file(&tmp_path).expect("load file");
    let _ = std::fs::remove_file(&tmp_path);

    let store = LabStore::open_in_memory().expect("in-memory sqlite");
    store.save_slot("quicksave_f5", &env).expect("save sqlite slot");
    let loaded_sqlite = store
        .load_slot("quicksave_f5")
        .expect("query sqlite slot")
        .expect("sqlite slot present");
    assert!(loaded_sqlite.verify_digest());

    for loaded_env in [&loaded_file, &loaded_sqlite] {
        let mut restored = NeuralSpaceSim::new(
            ModelArch::M1PerceptronMlp,
            DatasetId::D1ImageClassification,
            99,
        );
        for _ in 0..8 {
            restored.step_simulation();
        }
        restored.opto_clamp_drive = 0.77;
        restored.metabolic_flux = 2.41;
        restored.adversarial_margin = 12.34;
        restored.lesion_events = vec![(1, "StaleMarker".to_string())];

        restored
            .apply_workset_envelope(loaded_env)
            .expect("apply exact envelope");
        assert_eq!(restored.model, ModelArch::M13CerebralCortexGreyMatter);
        assert_eq!(restored.dataset_id, DatasetId::D4PlantSpecies);
        assert_eq!(restored.neurons.len(), sim.neurons.len());
        assert_eq!(restored.synapses.len(), sim.synapses.len());
        assert!((restored.synapses[0].weight - 1.777).abs() < 1e-6);
        assert!(restored.neurons[target_n].ablated);
        assert_eq!(restored.neurons[clamp_n].opto_clamp, OptoClamp::ChR2Excite);
        assert_eq!(restored.severed_count(), sim.severed_count());
        assert_eq!(restored.step_count, sim.step_count);
        assert_eq!(restored.loss_history, sim.loss_history);
        assert_eq!(restored.metric_history, sim.metric_history);
        assert_eq!(restored.pre_lesion_metric, sim.pre_lesion_metric);
        assert_eq!(restored.acute_lesion_metric, sim.acute_lesion_metric);
        assert_eq!(restored.lesion_events, sim.lesion_events);
        assert_eq!(restored.opto_clamp_drive.to_bits(), sim.opto_clamp_drive.to_bits());
        assert_eq!(restored.metabolic_flux.to_bits(), sim.metabolic_flux.to_bits());
        assert_eq!(restored.adversarial_margin.to_bits(), sim.adversarial_margin.to_bits());
        assert_eq!(restored.last_prediction.len(), sim.last_prediction.len());
        for (a, b) in restored.last_prediction.iter().zip(&sim.last_prediction) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (rest_n, orig_n) in restored.neurons.iter().zip(&sim.neurons) {
            assert_eq!(rest_n.activation.to_bits(), orig_n.activation.to_bits());
        }
    }

    // Legacy envelope compatibility (without neurons/synapses/R2.4 keys)
    let legacy_json_no_digest = r#"{
        "schema_version": "neurospace.workset.v1",
        "model": "M11CorticalColumnsHtm",
        "dataset": "D6RoboticsNavigation",
        "goal": "MaxTaskFidelity",
        "render_mode": "AutoAdaptive",
        "manual_organic_blend": 0.5,
        "dataset_locked": true,
        "model_locked": false,
        "params": {
            "learning_rate": 0.035,
            "momentum": 0.85,
            "prune_threshold": 0.045,
            "plasticity_growth": 0.35,
            "hidden_scale": 1.0,
            "input_noise": 0.08,
            "adversarial_eps": 0.12,
            "flow_sample_rate": 0.7,
            "batch_size": 16,
            "continual_transfer": true
        },
        "step_count": 42,
        "primary_metric": 78.5,
        "current_loss": 0.12,
        "comparison_ledger": [],
        "sha256_digest": ""
    }"#;
    let mut legacy_env: WorksetEnvelope =
        serde_json::from_str(legacy_json_no_digest).expect("parse legacy");
    legacy_env.sha256_digest = legacy_env.compute_digest();
    assert!(legacy_env.verify_digest());

    // Confirm none of the newly added fields are emitted when re-serializing a legacy envelope
    let mut legacy_no_digest = legacy_env.clone();
    legacy_no_digest.sha256_digest.clear();
    let legacy_canonical = serde_json::to_string(&legacy_no_digest).expect("canonical legacy");
    for omitted_key in [
        "lesion_events",
        "opto_clamp_drive",
        "metabolic_flux",
        "adversarial_margin",
        "last_prediction",
    ] {
        assert!(!legacy_canonical.contains(omitted_key), "unexpected key {omitted_key}");
    }

    let mut legacy_target = NeuralSpaceSim::new(
        ModelArch::M1PerceptronMlp,
        DatasetId::D1ImageClassification,
        7,
    );
    legacy_target.lesion_events = vec![(3, "StaleMarker".to_string())];
    legacy_target.opto_clamp_drive = 1.99;
    legacy_target.metabolic_flux = 2.49;
    legacy_target.adversarial_margin = 11.11;

    legacy_target
        .apply_workset_envelope(&legacy_env)
        .expect("apply legacy envelope");
    assert_eq!(legacy_target.model, ModelArch::M11CorticalColumnsHtm);
    assert_eq!(legacy_target.step_count, 42);
    assert!(legacy_target.lesion_events.is_empty());
    assert!((legacy_target.opto_clamp_drive - 1.10).abs() < 1e-6);
    assert!((legacy_target.metabolic_flux - 2.49).abs() > 1e-3);
    let expected_margin = (100.0 - 0.12_f32 * 38.0).clamp(10.0, 99.0);
    assert!((legacy_target.adversarial_margin - expected_margin).abs() < 1e-4);
}

#[test]
fn loss_metric_history_and_lesion_events_track_accurately() {
    let mut sim = NeuralSpaceSim::new(
        ModelArch::M13CerebralCortexGreyMatter,
        DatasetId::D4PlantSpecies,
        2026,
    );
    for _ in 0..30 {
        sim.step_simulation();
    }
    assert!(sim.loss_history.len() >= 6);
    assert!(sim.metric_history.len() >= 6);

    let killed = sim.induce_focal_stroke();
    assert!(killed > 0);
    assert!(sim.pre_lesion_metric.is_some());
    assert!(sim.acute_lesion_metric.is_some());
    assert!(sim.lesion_events.iter().any(|(_, tag)| tag == "Stroke"));

    sim.heal_all_interventions();
    assert!(sim.pre_lesion_metric.is_none());
    assert!(sim.acute_lesion_metric.is_none());
    assert!(sim.lesion_events.is_empty());
}

#[test]
fn app_icon_rgba_buffer_is_valid_64x64() {
    let app_icon = app_egui_icon();
    assert_eq!(app_icon.width, 64);
    assert_eq!(app_icon.height, 64);
    assert_eq!(app_icon.rgba.len(), 64 * 64 * 4);
    assert!(app_icon.rgba.iter().skip(3).step_by(4).any(|&a| a > 200));
}

#[test]
fn workset_load_from_file_surfaces_missing_corrupt_and_tampered_errors() {
    let missing = std::env::temp_dir().join("neurospace_does_not_exist_999.json");
    assert!(WorksetEnvelope::load_from_file(&missing).is_err());

    let corrupt = std::env::temp_dir().join("neurospace_corrupt_999.json");
    std::fs::write(&corrupt, "{ invalid json").expect("write corrupt");
    assert!(WorksetEnvelope::load_from_file(&corrupt).is_err());
    let _ = std::fs::remove_file(&corrupt);

    let sim = NeuralSpaceSim::new(ModelArch::M1PerceptronMlp, DatasetId::D1ImageClassification, 7);
    let mut env = WorksetEnvelope::from_sim(&sim, RenderMode::AutoAdaptive, 0.5);
    env.sha256_digest = "0000deadbeef".to_string();
    let tampered = std::env::temp_dir().join("neurospace_tampered_999.json");
    env.save_to_file(&tampered).expect("save tampered");
    let err = WorksetEnvelope::load_from_file(&tampered).expect_err("must reject bad sha256");
    assert!(err.contains("SHA-256"));
    let _ = std::fs::remove_file(&tampered);
}

#[test]
fn dataset_and_model_from_code_reject_invalid_and_accept_valid() {
    assert_eq!(DatasetId::from_code("D1"), Ok(DatasetId::D1ImageClassification));
    assert_eq!(DatasetId::from_code("d4"), Ok(DatasetId::D4PlantSpecies));
    let d_err = DatasetId::from_code("D99").expect_err("D99 must be rejected");
    assert!(d_err.contains("D99") && d_err.contains("D1..D7"), "err={d_err}");

    assert_eq!(ModelArch::from_code("M0"), Ok(ModelArch::M0MinimalPerceptron));
    assert_eq!(
        ModelArch::from_code("m13"),
        Ok(ModelArch::M13CerebralCortexGreyMatter)
    );
    let m_err = ModelArch::from_code("M99").expect_err("M99 must be rejected");
    assert!(m_err.contains("M99") && m_err.contains("M0..M14"), "err={m_err}");
}

#[test]
fn headless_gui_shortcuts_f1_escape_and_focus_guarded_space() {
    let ctx = egui::Context::default();
    let mut app = NeuroSpaceApp::new_headless();
    assert!(app.running);
    assert!(!app.show_about_modal);

    let run_frame = |app: &mut NeuroSpaceApp, key: Option<egui::Key>, focus_text: bool| {
        let mut raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1440.0, 900.0),
            )),
            ..Default::default()
        };
        if let Some(k) = key {
            raw.events.push(egui::Event::Key {
                key: k,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            });
        }
        let mut dummy_buf = String::new();
        let _ = ctx.run(raw, |ctx| {
            if focus_text {
                egui::Window::new("test_focus_holder").show(ctx, |ui| {
                    let resp = ui.text_edit_singleline(&mut dummy_buf);
                    resp.request_focus();
                });
            }
            app.ui_step(ctx);
        });
    };

    // Warmup frame without focus
    run_frame(&mut app, None, false);

    // Space toggles running when unfocused
    run_frame(&mut app, Some(egui::Key::Space), false);
    assert!(!app.running, "Space should pause when unfocused");
    run_frame(&mut app, Some(egui::Key::Space), false);
    assert!(app.running, "Space should resume when unfocused");

    // Establish focused text input on a warmup frame, then verify Space is ignored
    run_frame(&mut app, None, true);
    assert!(ctx.wants_keyboard_input());
    run_frame(&mut app, Some(egui::Key::Space), true);
    assert!(
        app.running,
        "Space must not toggle running when a text widget holds keyboard focus"
    );

    // Clear focus by rendering without the focus window and surrendering focus
    ctx.memory_mut(|m| {
        if let Some(fid) = m.focused() {
            m.surrender_focus(fid);
        }
    });
    run_frame(&mut app, None, false);

    // F1 opens About modal; Escape closes About modal first, then clears selected_neuron
    app.selected_neuron = Some(0);
    run_frame(&mut app, Some(egui::Key::F1), false);
    assert!(app.show_about_modal, "F1 should open About modal");

    run_frame(&mut app, Some(egui::Key::Escape), false);
    assert!(!app.show_about_modal, "First Escape closes About modal");
    assert_eq!(
        app.selected_neuron,
        Some(0),
        "First Escape leaves selected_neuron intact"
    );

    run_frame(&mut app, Some(egui::Key::Escape), false);
    assert_eq!(
        app.selected_neuron, None,
        "Second Escape clears selected_neuron"
    );

    // F1 toggles About open and closed again
    run_frame(&mut app, Some(egui::Key::F1), false);
    assert!(app.show_about_modal);
    run_frame(&mut app, Some(egui::Key::F1), false);
    assert!(!app.show_about_modal);
}

#[test]
fn adversarial_margin_decreases_monotonically_with_epsilon() {
    for arch in [
        ModelArch::M1PerceptronMlp,
        ModelArch::M13CerebralCortexGreyMatter,
    ] {
        let mut sim = NeuralSpaceSim::new(arch, DatasetId::D4PlantSpecies, 2026);
        for _ in 0..60 {
            sim.step_simulation();
        }
        let epsilons = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40];
        let mut margins = Vec::with_capacity(epsilons.len());
        let mut clean_scores = Vec::with_capacity(epsilons.len());
        for &eps in &epsilons {
            sim.params.adversarial_eps = eps;
            sim.evaluate_validation_core();
            assert!(
                sim.adversarial_margin.is_finite()
                    && (0.0..=100.0).contains(&sim.adversarial_margin)
            );
            margins.push(sim.adversarial_margin);
            clean_scores.push(sim.primary_metric);
        }
        for w in clean_scores.windows(2) {
            assert!(
                (w[0] - w[1]).abs() < 1e-4,
                "clean primary_metric must stay invariant across epsilons"
            );
        }
        for (i, w) in margins.windows(2).enumerate() {
            assert!(
                w[1] <= w[0] + 1e-4,
                "{:?} margin increased from eps={} ({:.3}) to eps={} ({:.3})",
                arch,
                epsilons[i],
                w[0],
                epsilons[i + 1],
                w[1]
            );
        }
        assert!(
            margins[0] > margins[margins.len() - 1] + 1.0,
            "{:?} margin should drop substantially from eps=0 ({:.2}) to eps=0.40 ({:.2})",
            arch,
            margins[0],
            margins[margins.len() - 1]
        );
    }
}

#[test]
fn m7_spiking_lif_exponential_decay_and_asymmetric_stdp() {
    // 1. Verify exact exp(-dt / n.tau) subthreshold membrane leak across distinct tau constants
    let mut sim = NeuralSpaceSim::new(
        ModelArch::M7SpikingLifStdp,
        DatasetId::D4PlantSpecies,
        2026,
    );
    let exc_indices: Vec<usize> = sim
        .neurons
        .iter()
        .enumerate()
        .filter(|(_, n)| n.role == NeuronRole::ExcitatoryHidden)
        .map(|(i, _)| i)
        .collect();
    assert!(exc_indices.len() >= 2);
    let fast_idx = exc_indices[0];
    let slow_idx = exc_indices[1];

    for syn in &mut sim.synapses {
        syn.severed = true;
    }
    sim.neurons[fast_idx].tau = 0.45;
    sim.neurons[slow_idx].tau = 1.00;
    sim.neurons[fast_idx].bias = 0.0;
    sim.neurons[slow_idx].bias = 0.0;
    sim.neurons[fast_idx].membrane_v = 0.45;
    sim.neurons[slow_idx].membrane_v = 0.45;

    let zeros = vec![0.0; sim.dataset_id.input_dim()];
    let _ = sim.forward_sample(&zeros, false);

    // M7 runs `forward_passes()` passes per forward_sample
    let total_dt = (sim.forward_passes() as f32) * M7_LIF_DT_PASS;
    let expected_fast = 0.45 * (-total_dt / 0.45).exp();
    let expected_slow = 0.45 * (-total_dt / 1.00).exp();
    assert!(
        (sim.neurons[fast_idx].membrane_v - expected_fast).abs() < 1e-5,
        "got {}, expected {}",
        sim.neurons[fast_idx].membrane_v,
        expected_fast
    );
    assert!(
        (sim.neurons[slow_idx].membrane_v - expected_slow).abs() < 1e-5,
        "got {}, expected {}",
        sim.neurons[slow_idx].membrane_v,
        expected_slow
    );
    assert!(sim.neurons[slow_idx].membrane_v > sim.neurons[fast_idx].membrane_v);

    // 2. Verify asymmetric trace-based STDP helper & live step_simulation potentiation/depression
    assert!(stdp_trace_delta(0.75, true, 0.0, false) > 0.0);
    assert!(stdp_trace_delta(0.0, false, 0.75, true) < 0.0);

    let mut stdp_sim = NeuralSpaceSim::new(
        ModelArch::M7SpikingLifStdp,
        DatasetId::D4PlantSpecies,
        2026,
    );
    stdp_sim.params.learning_rate = 0.05;
    stdp_sim.params.momentum = 0.0;
    stdp_sim.params.batch_size = 4;
    stdp_sim.opto_clamp_drive = 1.1;

    // Locate an excitatory synapse (non-inhibitory pre -> hidden post)
    let target_syn_idx = stdp_sim
        .synapses
        .iter()
        .position(|s| {
            stdp_sim.neurons[s.from].role == NeuronRole::ExcitatoryHidden
                && stdp_sim.neurons[s.to].role == NeuronRole::ExcitatoryHidden
        })
        .expect("excitatory hidden->hidden synapse");
    let pre_idx = stdp_sim.synapses[target_syn_idx].from;
    let post_idx = stdp_sim.synapses[target_syn_idx].to;

    // Isolate target synapse so post_grad == 0 and no unrelated drive triggers spurious spikes
    for (i, syn) in stdp_sim.synapses.iter_mut().enumerate() {
        syn.severed = i != target_syn_idx;
        syn.velocity = 0.0;
    }
    stdp_sim.synapses[target_syn_idx].weight = 0.25;
    stdp_sim.neurons[pre_idx].bias = 0.0;
    stdp_sim.neurons[post_idx].bias = 0.0;

    // (a) Pre-before-post: Tick 1 pre fires (post silenced), Tick 2 post fires (pre silent)
    stdp_sim.neurons[pre_idx].opto_clamp = OptoClamp::ChR2Excite;
    stdp_sim.neurons[post_idx].opto_clamp = OptoClamp::NpHRSilence;
    stdp_sim.step_simulation();

    let w_before_ltp = stdp_sim.synapses[target_syn_idx].weight;
    stdp_sim.neurons[pre_idx].opto_clamp = OptoClamp::None;
    stdp_sim.neurons[post_idx].opto_clamp = OptoClamp::ChR2Excite;
    stdp_sim.synapses[target_syn_idx].velocity = 0.0;
    stdp_sim.step_simulation();
    let w_after_ltp = stdp_sim.synapses[target_syn_idx].weight;
    assert!(
        w_after_ltp > w_before_ltp,
        "pre-before-post must potentiate (dw > 0): before={w_before_ltp}, after={w_after_ltp}"
    );

    // (b) Post-before-pre: Reset traces/velocities, Tick 1 post fires (pre silenced), Tick 2 pre fires (post silent)
    stdp_sim.clear_all_clamps();
    for n in &mut stdp_sim.neurons {
        n.spike_trace = 0.0;
        n.membrane_v = 0.0;
    }
    stdp_sim.synapses[target_syn_idx].weight = 0.25;
    stdp_sim.synapses[target_syn_idx].velocity = 0.0;

    stdp_sim.neurons[post_idx].opto_clamp = OptoClamp::ChR2Excite;
    stdp_sim.neurons[pre_idx].opto_clamp = OptoClamp::NpHRSilence;
    stdp_sim.step_simulation();

    let w_before_ltd = stdp_sim.synapses[target_syn_idx].weight;
    stdp_sim.neurons[post_idx].opto_clamp = OptoClamp::None;
    stdp_sim.neurons[pre_idx].opto_clamp = OptoClamp::ChR2Excite;
    stdp_sim.synapses[target_syn_idx].velocity = 0.0;
    stdp_sim.step_simulation();
    let w_after_ltd = stdp_sim.synapses[target_syn_idx].weight;
    assert!(
        w_after_ltd < w_before_ltd,
        "post-before-pre must depress (dw < 0): before={w_before_ltd}, after={w_after_ltd}"
    );
}

#[test]
fn m13_cortex_apical_feedback_separation_and_output_goals() {
    let mut sim = NeuralSpaceSim::new(
        ModelArch::M13CerebralCortexGreyMatter,
        DatasetId::D4PlantSpecies,
        2026,
    );
    for _ in 0..25 {
        sim.step_simulation();
    }
    let feats = sim.active_sample.features.clone();
    let _ = sim.forward_sample(&feats, false);
    let mean_ca_intact: f32 = sim
        .neurons
        .iter()
        .filter(|n| n.role.is_pyramidal())
        .map(|n| n.apical_ca_burst)
        .sum::<f32>();
    assert!(mean_ca_intact > 0.01, "intact L1 feedback should drive pyramidal Ca2+");

    let severed = sim.sever_feedback_tracts();
    assert!(severed > 0);
    for _ in 0..5 {
        let _ = sim.forward_sample(&feats, false);
    }
    let mean_ca_severed: f32 = sim
        .neurons
        .iter()
        .filter(|n| n.role.is_pyramidal())
        .map(|n| n.apical_ca_burst)
        .sum::<f32>();
    assert!(
        mean_ca_severed < mean_ca_intact * 0.5,
        "severing is_feedback tracts must drop apical_ca_burst ({mean_ca_severed} vs {mean_ca_intact})"
    );

    for goal in [
        OutputGoal::AdversarialImmunity,
        OutputGoal::FreeEnergyCalibration,
    ] {
        let mut gsim = NeuralSpaceSim::new(
            ModelArch::M1PerceptronMlp,
            DatasetId::D4PlantSpecies,
            2026,
        );
        gsim.goal = goal;
        for _ in 0..20 {
            gsim.step_simulation();
        }
        assert!(gsim.current_loss.is_finite());
        assert!(gsim.adversarial_margin.is_finite());
        if goal == OutputGoal::FreeEnergyCalibration {
            assert!(gsim.pc_mean_free_energy > 0.0 && gsim.pc_mean_free_energy.is_finite());
        }
    }
}

#[test]
fn incremental_locked_sweep_completes_and_cancels_cleanly() {
    let mut sim = NeuralSpaceSim::new(
        ModelArch::M1PerceptronMlp,
        DatasetId::D4PlantSpecies,
        2026,
    );
    sim.dataset_locked = true;
    sim.start_locked_sweep(6);
    assert!(sim.active_sweep.is_some());

    let mut prev_frac = 0.0f32;
    let mut ticks = 0usize;
    while let Some(prog) = sim.sweep_progress() {
        assert!(prog.fraction() >= prev_frac - 1e-5);
        prev_frac = prog.fraction();
        if !sim.advance_locked_sweep(12) {
            break;
        }
        ticks += 1;
        assert!(ticks < 200);
    }
    assert!(sim.active_sweep.is_none());
    assert_eq!(sim.model, ModelArch::M1PerceptronMlp);
    assert_eq!(sim.comparison_ledger.len(), 15);

    // Cancellation mid-sweep restores original model & dataset
    sim.start_locked_sweep(10);
    let _ = sim.advance_locked_sweep(25);
    assert!(sim.active_sweep.is_some());
    sim.cancel_locked_sweep();
    assert!(sim.active_sweep.is_none());
    assert_eq!(sim.model, ModelArch::M1PerceptronMlp);
    assert_eq!(sim.dataset_id, DatasetId::D4PlantSpecies);
}

#[test]
fn headless_gui_camera_probe_hotkeys_and_3d_clipping_and_bezier() {
    let ctx = egui::Context::default();
    let mut app = NeuroSpaceApp::new_headless();
    app.running = false;

    let run_key = |app: &mut NeuroSpaceApp, key: Option<egui::Key>, mods: egui::Modifiers, focus: bool| {
        let mut raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1440.0, 900.0),
            )),
            ..Default::default()
        };
        if let Some(k) = key {
            raw.events.push(egui::Event::Key {
                key: k,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: mods,
            });
        }
        let mut dummy = String::new();
        let _ = ctx.run(raw, |ctx| {
            if focus {
                egui::Window::new("focus_guard").show(ctx, |ui| {
                    ui.text_edit_singleline(&mut dummy).request_focus();
                });
            }
            app.ui_step(ctx);
        });
    };

    // Unfocused probe tool & single-step hotkeys
    run_key(&mut app, Some(egui::Key::X), egui::Modifiers::NONE, false);
    assert_eq!(app.probe_tool, ProbeTool::AblateLesion);
    run_key(&mut app, Some(egui::Key::E), egui::Modifiers::NONE, false);
    assert_eq!(app.probe_tool, ProbeTool::ChR2Excite);
    run_key(&mut app, Some(egui::Key::S), egui::Modifiers::NONE, false);
    assert_eq!(app.probe_tool, ProbeTool::NpHRSilence);
    run_key(&mut app, Some(egui::Key::I), egui::Modifiers::NONE, false);
    assert_eq!(app.probe_tool, ProbeTool::Inspect);

    let s0 = app.sim.step_count;
    run_key(&mut app, Some(egui::Key::N), egui::Modifiers::NONE, false);
    assert_eq!(app.sim.step_count, s0 + 1);
    run_key(&mut app, Some(egui::Key::Period), egui::Modifiers::NONE, false);
    assert_eq!(app.sim.step_count, s0 + 2);

    // Camera presets 1-4, A, R
    run_key(&mut app, Some(egui::Key::Num2), egui::Modifiers::NONE, false);
    assert!(app.camera.preset_goal.is_some());
    assert!(!app.camera.auto_orbit);
    for _ in 0..40 {
        app.camera.damp_step(0.016);
    }
    assert!(app.camera.yaw.abs() < 0.05 && app.camera.pitch.abs() < 0.05);

    run_key(&mut app, Some(egui::Key::A), egui::Modifiers::NONE, false);
    assert!(app.camera.auto_orbit);
    run_key(&mut app, Some(egui::Key::R), egui::Modifiers::NONE, false);
    assert!(app.camera.preset_goal.is_some());

    // Guard check: focused text box blocks S / N / 4
    run_key(&mut app, None, egui::Modifiers::NONE, true);
    assert!(ctx.wants_keyboard_input());
    run_key(&mut app, Some(egui::Key::S), egui::Modifiers::NONE, true);
    assert_eq!(app.probe_tool, ProbeTool::Inspect);
    let step_before = app.sim.step_count;
    run_key(&mut app, Some(egui::Key::N), egui::Modifiers::NONE, true);
    assert_eq!(app.sim.step_count, step_before);

    // 3D cubic Bezier endpoints & near-plane segment clipping
    let p0 = glam::Vec3::new(-4.0, 0.0, 0.0);
    let p1 = glam::Vec3::new(-1.0, 3.0, 2.0);
    let p2 = glam::Vec3::new(1.0, -2.0, -2.0);
    let p3 = glam::Vec3::new(4.0, 1.0, 0.0);
    assert!((cubic_bezier_3d(p0, p1, p2, p3, 0.0) - p0).length() < 1e-6);
    assert!((cubic_bezier_3d(p0, p1, p2, p3, 1.0) - p3).length() < 1e-6);

    let cam = OrbitCamera3D::default();
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
    let vp = cam.view_proj(800.0 / 600.0);
    let eye = cam.eye_position();
    let behind_eye = eye + (eye - cam.target).normalize() * 3.0;
    let in_front = glam::Vec3::ZERO;
    assert!(
        cam.project(&vp, rect, behind_eye).is_none(),
        "point behind eye must cull"
    );
    assert!(
        cam.project_segment(&vp, rect, behind_eye, in_front).is_some(),
        "segment crossing near plane must clip cleanly instead of popping out"
    );
    let far_right = glam::Vec3::new(60.0, 0.0, 0.0);
    assert!(
        cam.project(&vp, rect, far_right).is_none(),
        "far offscreen point outside ndc bounds"
    );
    assert!(
        cam.project_segment(&vp, rect, in_front, far_right).is_some(),
        "segment exiting viewport edge must clip cleanly without edge pop-out"
    );
}

#[test]
fn network_efficiency_and_firing_rate_respond_to_ablations_and_clamps() {
    let mut sim = NeuralSpaceSim::new(
        ModelArch::M13CerebralCortexGreyMatter,
        DatasetId::D4PlantSpecies,
        2026,
    );
    for _ in 0..15 {
        sim.step_simulation();
    }
    let (eff_intact, rate_intact) = sim.compute_network_efficiency_and_firing_rate();
    assert!(eff_intact > 0.0 && eff_intact <= 1.0);
    assert!(rate_intact > 0.0 && rate_intact.is_finite());

    let severed = sim.sever_feedback_tracts();
    assert!(severed > 0);
    let _ = sim.induce_focal_stroke();
    let (eff_lesioned, _) = sim.compute_network_efficiency_and_firing_rate();
    assert!(eff_lesioned <= eff_intact + 1e-5);
}

#[test]
fn plasticity_bifurcation_sweep_produces_regime_transitions() {
    let sim = NeuralSpaceSim::new(
        ModelArch::M13CerebralCortexGreyMatter,
        DatasetId::D4PlantSpecies,
        2026,
    );
    let digest = sim.run_plasticity_bifurcation_sweep(25);
    assert_eq!(digest.points.len(), 6);
    assert!(digest.critical_prune_threshold > 0.0 && digest.critical_prune_threshold <= 0.25);
    assert!(digest.peak_efficiency_score > 0.0);
    assert_eq!(digest.points[0].regime_label, "Hyperplastic Dense");
    for p in &digest.points {
        assert!(p.network_efficiency.is_finite() && p.network_efficiency >= 0.0);
        assert!(p.mean_firing_rate.is_finite() && p.mean_firing_rate >= 0.0);
        assert!(p.primary_score.is_finite());
    }
    assert!(
        digest.points[0].active_synapses >= digest.points[5].active_synapses,
        "Hyperplastic regime should retain at least as many synapses as heavy pruning"
    );
}

#[test]
fn plasticity_bifurcation_digest_json_and_csv_roundtrip() {
    let sim = NeuralSpaceSim::new(ModelArch::M11CorticalColumnsHtm, DatasetId::D6RoboticsNavigation, 7);
    let digest = sim.run_plasticity_bifurcation_sweep(10);
    let json = digest.to_json_pretty().expect("serialize bifurcation json");
    let decoded: neurospace_lab::engine::PlasticityBifurcationDigest =
        serde_json::from_str(&json).expect("roundtrip bifurcation json");
    assert_eq!(decoded.points.len(), 6);
    assert_eq!(decoded.model, ModelArch::M11CorticalColumnsHtm);

    let csv = digest.to_csv();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), 7);
    assert!(lines[0].contains("network_efficiency"));
    assert!(lines[0].contains("mean_firing_rate"));
    assert!(lines[0].contains("regime_label"));
}

#[test]
fn ctrl_k_palette_searches_regions_plasticity_stimulation_views_and_exports() {
    let entries = build_palette_entries();
    assert!(entries.len() >= 30);

    let region_hits = search_palette_entries(&entries, "thick-tufted", 5);
    assert!(region_hits
        .iter()
        .any(|e| matches!(e.action, PaletteAction::FocusCorticalRole(NeuronRole::ThickPyramidalL5))));

    let plast_hits = search_palette_entries(&entries, "neurogenesis", 5);
    assert!(plast_hits
        .iter()
        .any(|e| matches!(e.action, PaletteAction::ApplyPlasticityProtocol("neurogenesis"))));

    let stim_hits = search_palette_entries(&entries, "chr2", 5);
    assert!(stim_hits
        .iter()
        .any(|e| matches!(e.action, PaletteAction::ApplyStimulationPreset("chr2_drive"))));

    let view_hits = search_palette_entries(&entries, "sagittal", 5);
    assert!(view_hits
        .iter()
        .any(|e| matches!(e.action, PaletteAction::SetCameraPreset(2))));

    let exp_hits = search_palette_entries(&entries, "bifurcation csv", 5);
    assert!(exp_hits
        .iter()
        .any(|e| matches!(e.action, PaletteAction::ExportBifurcationCsv)));
}

#[test]
fn headless_gui_ctrl_k_blocks_hotkeys_and_executes_region_and_protocol() {
    let ctx = egui::Context::default();
    let mut app = NeuroSpaceApp::new_headless();
    app.running = false;

    let send = |app: &mut NeuroSpaceApp, key: egui::Key, mods: egui::Modifiers, text: Option<&str>| {
        let mut raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1440.0, 900.0),
            )),
            modifiers: mods,
            ..Default::default()
        };
        if let Some(t) = text {
            raw.events.push(egui::Event::Text(t.to_string()));
        }
        raw.events.push(egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: mods,
        });
        let _ = ctx.run(raw, |ctx| app.ui_step(ctx));
    };

    // Warmup
    let _ = ctx.run(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1440.0, 900.0),
            )),
            ..Default::default()
        },
        |ctx| app.ui_step(ctx),
    );

    send(&mut app, egui::Key::K, egui::Modifiers::CTRL, None);
    assert!(app.cmd_palette_open);
    send(&mut app, egui::Key::S, egui::Modifiers::NONE, Some("spiny stellate"));
    assert_eq!(app.probe_tool, ProbeTool::Inspect, "Typing in Ctrl+K must not switch probe tool");
    send(&mut app, egui::Key::Enter, egui::Modifiers::NONE, None);
    assert!(!app.cmd_palette_open);
    let sel = app.selected_neuron.expect("selected L4 neuron");
    assert_eq!(app.sim.neurons[sel].role, NeuronRole::SpinyStellateL4);

    app.execute_palette_action(PaletteAction::ApplyPlasticityProtocol("pruning"));
    assert!((app.sim.params.prune_threshold - 0.14).abs() < 1e-5);
}

#[test]
fn headless_gui_ctrl_k_executes_plasticity_sweep_and_opens_digest_modal() {
    let mut app = NeuroSpaceApp::new_headless();
    app.running = false;
    assert!(app.last_bifurcation_digest.is_none());
    app.execute_palette_action(PaletteAction::RunPlasticitySweep);
    assert!(app.show_bifurcation_modal);
    let digest = app.last_bifurcation_digest.as_ref().expect("digest populated");
    assert_eq!(digest.points.len(), 6);
}

#[test]
fn headless_gui_escape_cascades_palette_and_bifurcation_modals() {
    let ctx = egui::Context::default();
    let mut app = NeuroSpaceApp::new_headless();
    app.running = false;
    app.cmd_palette_open = true;
    app.show_bifurcation_modal = true;
    app.show_about_modal = true;
    app.selected_neuron = Some(0);

    let press_esc = |app: &mut NeuroSpaceApp| {
        let mut raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1440.0, 900.0),
            )),
            ..Default::default()
        };
        raw.events.push(egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let _ = ctx.run(raw, |ctx| app.ui_step(ctx));
    };

    press_esc(&mut app);
    assert!(!app.cmd_palette_open);
    assert!(app.show_bifurcation_modal);

    press_esc(&mut app);
    assert!(!app.show_bifurcation_modal);
    assert!(app.show_about_modal);

    press_esc(&mut app);
    assert!(!app.show_about_modal);
    assert_eq!(app.selected_neuron, Some(0));

    press_esc(&mut app);
    assert!(app.selected_neuron.is_none());
}

#[test]
fn connectome_laminar_audit_ei_balance_and_exports() {
    let mut sim = NeuralSpaceSim::new(
        ModelArch::M13CerebralCortexGreyMatter,
        DatasetId::D4PlantSpecies,
        2026,
    );
    for _ in 0..20 {
        sim.step_simulation();
    }
    let baseline = sim.compute_connectome_laminar_audit();
    assert!(baseline.active_neurons > 0);
    assert!(baseline.active_synapses > 0);
    assert!(baseline.directed_density > 0.0 && baseline.directed_density <= 1.0);
    assert!(baseline.clustering_coefficient >= 0.0 && baseline.clustering_coefficient <= 1.0);
    assert!(baseline.global_efficiency > 0.0);
    assert!(baseline.inhibitory_synapses > 0);
    assert!(baseline.ei_weight_ratio > 0.0 && baseline.ei_weight_ratio.is_finite());
    assert!(
        baseline.layers.len() >= 5,
        "M13 cortex should expose >= 5 distinct laminar/role groups, got {}",
        baseline.layers.len()
    );

    let json = baseline.to_json_pretty().expect("serialize connectome JSON");
    let parsed: ConnectomeLaminarAudit =
        serde_json::from_str(&json).expect("deserialize connectome JSON");
    assert_eq!(parsed.layers.len(), baseline.layers.len());

    let csv = baseline.to_csv();
    assert_eq!(csv.lines().count(), baseline.layers.len() + 1);
    assert!(csv.contains("ei_weight_ratio"));

    // Induce focal stroke and verify active count decreases and ablated count increases
    let ablated = sim.induce_focal_stroke();
    assert!(ablated > 0);
    let post_stroke = sim.compute_connectome_laminar_audit();
    assert_eq!(post_stroke.ablated_neurons, ablated);
    assert!(post_stroke.active_neurons < baseline.active_neurons);
}

#[test]
fn headless_gui_ctrl_k_connectome_audit_and_esc_cascade() {
    let ctx = egui::Context::default();
    let mut app = NeuroSpaceApp::new_headless();
    app.running = false;
    assert!(app.last_connectome_audit.is_none());
    app.execute_palette_action(PaletteAction::RunConnectomeAudit);
    assert!(app.show_connectome_audit_modal);
    let audit = app
        .last_connectome_audit
        .as_ref()
        .expect("connectome audit populated");
    assert!(!audit.layers.is_empty());

    // Escape closes connectome audit modal before touching other state
    let mut raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1440.0, 900.0),
        )),
        ..Default::default()
    };
    raw.events.push(egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    });
    let _ = ctx.run(raw, |c| app.ui_step(c));
    assert!(!app.show_connectome_audit_modal);
}

#[test]
fn adversarial_lesion_stress_audit_and_ctrl_k_modal() {
    let sim = NeuralSpaceSim::new(
        ModelArch::M13CerebralCortexGreyMatter,
        DatasetId::D4PlantSpecies,
        2026,
    );
    let audit = sim.run_robustness_and_lesion_audit(20, 12);
    assert_eq!(audit.epsilon_sweep.len(), 6);
    assert_eq!(audit.lesion_scenarios.len(), 3);
    assert!(audit.robustness_auc > 0.0 && audit.robustness_auc <= 1.0);
    assert!(audit.epsilon_sweep[0].adversarial_score >= audit.epsilon_sweep[5].adversarial_score - 1e-3);
    for s in &audit.lesion_scenarios {
        assert!(s.affected_elements > 0, "scenario {} affected 0 elements", s.scenario);
    }

    let json = audit.to_json_pretty().expect("serialize robustness JSON");
    let parsed: neurospace_lab::engine::AdversarialLesionStressAudit =
        serde_json::from_str(&json).expect("deserialize robustness JSON");
    assert_eq!(parsed.epsilon_sweep.len(), 6);
    assert_eq!(parsed.lesion_scenarios.len(), 3);

    let csv = audit.to_csv();
    assert_eq!(csv.lines().count(), 1 + 6 + 3);
    assert!(csv.contains("Focal Stroke"));

    let ctx = egui::Context::default();
    let mut app = NeuroSpaceApp::new_headless();
    app.running = false;
    app.execute_palette_action(PaletteAction::RunRobustnessAudit);
    assert!(app.show_robustness_audit_modal);
    assert!(app.last_robustness_audit.is_some());

    let mut raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1440.0, 900.0),
        )),
        ..Default::default()
    };
    raw.events.push(egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    });
    let _ = ctx.run(raw, |c| app.ui_step(c));
    assert!(!app.show_robustness_audit_modal);
}

#[test]
fn spectral_synchrony_audit_computes_bandpower_exports_and_modal_lifecycle() {
    let sim = NeuralSpaceSim::new(
        ModelArch::M13CerebralCortexGreyMatter,
        DatasetId::D4PlantSpecies,
        2026,
    );
    let audit = sim.run_spectral_synchrony_audit(20, 48);
    assert_eq!(audit.window_steps, 48);
    let band_sum = audit.delta_power_rel
        + audit.theta_power_rel
        + audit.alpha_power_rel
        + audit.beta_power_rel
        + audit.gamma_power_rel;
    assert!(
        (band_sum - 1.0).abs() < 1e-6,
        "relative bandpowers must sum to 1.0, got {band_sum}"
    );
    assert!((0.0..=1.0).contains(&audit.spectral_entropy));
    assert!((0.0..=1.0).contains(&audit.synchrony_index));
    assert!(audit.mean_fano_factor.is_finite() && audit.mean_fano_factor >= 0.0);
    assert!(audit.branching_ratio_sigma.is_finite() && audit.branching_ratio_sigma >= 0.0);
    assert!(!audit.layer_stats.is_empty());

    let json = audit.to_json_pretty().expect("serialize spectral JSON");
    let parsed: neurospace_lab::engine::SpectralSynchronyAudit =
        serde_json::from_str(&json).expect("deserialize spectral JSON");
    assert_eq!(parsed.window_steps, 48);
    assert_eq!(parsed.layer_stats.len(), audit.layer_stats.len());

    let csv = audit.to_csv();
    assert_eq!(csv.lines().count(), 1 + 2 + 5 + audit.layer_stats.len());
    assert!(csv.contains("delta_0.5_4Hz"));

    let ctx = egui::Context::default();
    let mut app = NeuroSpaceApp::new_headless();
    app.running = false;
    app.execute_palette_action(PaletteAction::RunSpectralAudit);
    assert!(app.show_spectral_audit_modal);
    assert!(app.last_spectral_audit.is_some());

    let mut raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1440.0, 900.0),
        )),
        ..Default::default()
    };
    raw.events.push(egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    });
    let _ = ctx.run(raw, |c| app.ui_step(c));
    assert!(!app.show_spectral_audit_modal);
}
