# Training scripts

pi0.5 runs in openpi's environment (`bdc2cb9`). `A2_CKPT` is the checkpoint to start from (a folder with `params/` and
`assets/`), `A2_OUT` the output folder, `HF_LEROBOT_HOME` the folder of the datasets.

| Step | Command |
|---|---|
| Check the mixer | `python mix_data.py` |
| First round (v3) | `A2_EXPERT=full python train_a2.py mix.json v3 6000 32` |
| Continue from an earlier result | `A2_INIT_NPZ=v3.npz A2_EXPERT=full A2_PEAK_LR=2e-5 python train_v4.py mix.json v4 4000 16` |
| Start from the average of two results | `python init_npz.py v3.npz v4.npz init.npz`, then as above from the merged average |
| Add self-play data to a mix | `python mix_r2.py mix.json $HF_LEROBOT_HOME mix_selfplay.json 0.3` |
| Make a normal checkpoint | `JAX_PLATFORMS=cpu python merge_v3.py <base> <result.npz> 1.0 <out>` |

`mix.json` lists dataset groups with their share of the samples, see `mix_data.py`. For v4 the shares were real DROID
0.35, pick 0.17, pick-and-place 0.22, place-next-to 0.13, colour 0.13. The last round used learning rate 1e-5.

A batch of 16 fits a 24 GB card (17.2 GB, 2.3 to 2.9 s per step on an RTX 4090). A batch of 32 does not.

`finetune_molmobot.sh` trains MolmoBot's action expert on one rented GPU with at least 55 GB free. It expects a private
Hugging Face dataset with the planner demonstrations and a list of allowed houses, which we do not publish, so read it
as a record of the settings. `export_expert.py` checks that only the action expert changed.

`droid_split.py` keeps 180 DROID episodes out of training, for a drift check.
