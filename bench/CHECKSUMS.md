# Checksums

Text files hashed with LF line endings. Python on Windows writes CRLF; `twins_md5.py` reads CRLF as LF.

## Map

| File | md5 | sha256 |
|---|---|---|
| `tobm/data/x/1/x_s0_n1_scenery.owl` | `1eb5c136e051a31e06ff7e0abda2aaa8` | `ef33db8e442bef25633abff2a14bcdef99e3b2c23b04c84045c8b6444436eaab` |

Same file in upstream lu-w/tobm v0.0.2 (`1b0ce9d`) and in the pinned fork (`eca0826`).

## Twin clips

md5 of `cat scenes/twins/*/meta.json scenes/twins/*/tracks.json scenes/twins/*/transcript_v1.txt` (C-locale glob order), as printed on the pods; `python twins_md5.py scenes/twins` computes the same.

| Set | Seeds | Command | Clips | md5 | Pod log |
|---|---|---|---|---|---|
| tw1 | 0–4 | `python make_twin_clips.py --seeds 0 1 2 3 4 --pairs 2` | 160 | `223325c9149e20db0f011a3383b9ea4c` | stue-big2 `big.log` |
| tw1 pole6 frames | 0–4 | `python render_pole.py --scenes scenes/twins --cams pole6` | 160 | `4a0a97c9762bd63ca40e42b46d937dfb` (`cat scenes/twins/*/pole_pole6/*.png`) | stue-big2 `big.log` |
| tw2 / H2b | 5–9 | `python make_twin_clips.py --seeds 5 6 7 8 9 --pairs 2` | 160 | `6c1f79dadf75dcb7337d89c6b8f3f0ed` | stue-fmt `fmt.log`, stue-h2b `h2b.log` |

Pod logs: `bench/results/revision/logs/` in the Zenodo record (`stue_model_outputs.zip`).
