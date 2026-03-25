python main.py --mode train \
  --config_name alignment \
  --data_definition 300W \
  --image_dir data_img \
  --annot_dir data_annot \
  --device_ids 0 \
  --ckpt_dir ckpts/300W-SEBlock \
  --batch_size 16 \
  --train_num_workers 0 \
  --val_num_workers 0 \