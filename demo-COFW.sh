python demo.py --device_ids=0 \
  --ckpt_dir=ckpts \
  --data_definition=COFW \
  --predictor_path=models/shape_predictor_68_face_landmarks.dat \
  --model_path=models/COFW_STARLoss_NME_4_62.pkl \
  --image_path=my_image.jpg \
  --output_path=demo_result.jpg \
  --no_show
