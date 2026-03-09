python main.py --mode=test --device_ids=0 \
  --image_dir=/Users/tanya/bs/STAR/data_img \
  --annot_dir=/Users/tanya/bs/STAR/data_annot \
  --data_definition=COFW \
  --pretrained_weight=/Users/tanya/bs/STAR/models/COFW_STARLoss_NME_4_62.pkl \
  --ckpt_dir=/Users/tanya/bs/STAR/ckpts \
  --test_file=test.fixed.tsv
