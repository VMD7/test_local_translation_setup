export NLTK_DATA=/home/bharatgen4/nltk_data
python3 /home/bharatgen4/Tasks/translation/scripts/translate_given_fields_final.py \
  --input_file_path /home/bharatgen4/Tasks/translation/yarn/pg19_dataset/pg19_english/train.jsonl \
  --output_dir /home/bharatgen4/Tasks/translation/yarn/pg19_dataset \
  --tgt_lang hi \
  --src_lang en \
  --id_field uuid \
  --translate_fields "text" \
  --copy_fields generator \
  --batch_size 1

