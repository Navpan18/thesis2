
# make root folder
mkdir -p plantseg-pipeline
cd plantseg-pipeline

# top-level files
touch README.md LICENSE pyproject.toml setup.cfg requirements.txt environment.yml Makefile .gitignore .env.example

# configs
mkdir -p configs
touch configs/data.yaml configs/logging.yaml \
      configs/stage0_audit.yaml configs/stage1_binary_precise.yaml configs/stage2_cascade.yaml \
      configs/stage3_ood_gating.yaml configs/stage4_label_boost.yaml configs/stage5_morphology.yaml \
      configs/stage6_calibration.yaml configs/stage7_multiclass.yaml

# data directories
mkdir -p data/plantseg/images/train data/plantseg/images/val data/plantseg/images/test
mkdir -p data/plantseg/annotations/train data/plantseg/annotations/val data/plantseg/annotations/test
mkdir -p data/plantseg/json data/manifests data/synthetic/copy_paste_bank data/synthetic/preview
touch data/plantseg/metadata.csv data/synthetic/recipes.yaml

# experiments outputs (empty initially)
mkdir -p experiments/stage1_binary experiments/stage2_cascade experiments/stage3_ood \
         experiments/stage4_labelboost experiments/stage5_morph experiments/stage6_calibrated \
         experiments/stage7_multiclass

# scripts
mkdir -p scripts
touch scripts/stage0_audit.py scripts/stage1_train_binary.py scripts/stage2_infer_proposals.py \
      scripts/stage2_train_verifier.py scripts/stage2_apply_verifier.py \
      scripts/stage3_train_ood_gate.py scripts/stage4_make_synthetic.py scripts/stage5_refine_masks.py \
      scripts/stage6_calibrate.py scripts/stage7_train_multiclass.py \
      scripts/eval_metrics.py scripts/export_inference.py

# core library
mkdir -p plantseg_core/{dataio,models/backbones,models/decoders,models/attention,losses,train,infer,metrics,calibration,utils}
touch plantseg_core/__init__.py

# core submodules
touch plantseg_core/dataio/{dataset.py,transforms.py,samplers.py,copy_paste.py,leaf_mask.py}
touch plantseg_core/models/{segmentor.py,verifier.py,ood_gate.py}
touch plantseg_core/models/backbones/{mobilenetv3.py,efficientnet_b2.py,swin_tiny.py}
touch plantseg_core/models/decoders/{fpn.py,segnext_head.py}
touch plantseg_core/models/attention/esca.py
touch plantseg_core/losses/{focal_tversky.py,topk_dice.py,boundary_dt.py,weighted_ce.py}
touch plantseg_core/train/{engine.py,optimizers.py,hooks.py,curriculum.py}
touch plantseg_core/infer/{tiler.py,postprocess.py}
touch plantseg_core/metrics/{pixel_pr.py,confusion.py,lesion_fppi.py,specificity.py,curves.py}
touch plantseg_core/calibration/{temperature.py,threshold_sweep.py}
touch plantseg_core/utils/{viz.py,logging.py,seed.py,config.py}

# analysis (replacing notebooks)
mkdir -p analysis
touch analysis/{stage0_audit_report.py,stage1_val_dashboard.py,stage2_error_mining.py,stage6_calibration_report.py}
