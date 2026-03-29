python evaluate.py --device_ids=0 \
  --image_dir=data_img \
  --ckpt_dir=ckpts \
  --data_definition=COFW \
  --model_path=models/COFW_STARLoss_NME_4_62.pkl \
  --metadata_path=data_annot/COFW/test.png.tsv \
  --mode=nme
