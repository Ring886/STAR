python evaluate.py --device_ids=0 \
  --image_dir=/Users/tanya/bs/STAR/data_img \
  --ckpt_dir=/Users/tanya/bs/STAR/ckpts \
  --data_definition=COFW \
  --model_path=/Users/tanya/bs/STAR/models/COFW_STARLoss_NME_4_62.pkl \
  --metadata_path=/Users/tanya/bs/STAR/data_annot/COFW/test.fixed.tsv \
  --mode=nme
