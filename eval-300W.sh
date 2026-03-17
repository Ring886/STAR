python evaluate.py --device_ids=0 \
  --image_dir=/Users/tanya/bs/STAR/data_img \
  --ckpt_dir=/Users/tanya/bs/STAR/ckpts \
  --data_definition=300W \
  --model_path=/Users/tanya/bs/STAR/models/300W_STARLoss_NME_2_87.pkl \
  --metadata_path=/Users/tanya/bs/STAR/data_annot/300W/test.tsv \
  --mode=nme
