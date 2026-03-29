python evaluate.py \
  --config_name alignment \
  --data_definition COFW \
  --ckpt_dir ckpts/COFW-SEBlock \
  --model_path models/COFW_SEBlock.pkl \
  --metadata_path data_annot/COFW/test.png.tsv \
  --image_dir data_img \
  --device_ids 0 \
  --mode nme
