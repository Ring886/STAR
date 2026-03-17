python demo.py --device_ids=0 \
  --ckpt_dir=/Users/tanya/bs/STAR/ckpts \
  --data_definition=300W \
  --predictor_path=/Users/tanya/bs/STAR/models/shape_predictor_68_face_landmarks.dat \
  --model_path=/Users/tanya/bs/STAR/models/300W_STARLoss_NME_2_87.pkl \
  --image_path=/Users/tanya/bs/STAR/my_image.jpg \
  --output_path=/Users/tanya/bs/STAR/demo_result.jpg \
  --no_show
