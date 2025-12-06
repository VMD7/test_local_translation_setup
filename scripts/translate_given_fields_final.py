import sqlite3
import tritonclient.http as http_client
from tritonclient.utils import *
import numpy as np
import json
import re
import concurrent.futures
import logging
import threading
import nltk
import sys
import argparse
import os
from datetime import datetime
import time
from tqdm import tqdm
import queue
import copy  # NEW import for deep copying


def get_current_time():
    """Returns the current server time in a formatted string."""
    return datetime.now().strftime("%d/%m/%y at %I:%M %p")


# Configure logging once
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('translation_script.log'),
        logging.StreamHandler()
    ]
)


start_time1 = get_current_time()
start_time = time.time()
logging.info(f"Translation started at: {start_time1}")


# Ensure NLTK punkt models are available
nltk.download('punkt', quiet=True)


ENABLE_SSL = False
ENDPOINT_URL = 'localhost:8000'
HTTP_HEADERS = {"Authorization": "Bearer __PASTE_KEY_HERE__"}


already_done = set()
global_pbar = None


# Function to extract text from JSONL file
def extract_text_from_jsonl(file_path, output_file_path, id_field, chunk_size=100000):
    """
    Yields chunks of JSON objects from a large JSONL file to process incrementally.
    """
    text_chunk = []
    total_lines = sum(1 for line in open(file_path, 'r', encoding='utf-8') if "error" not in line)
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)

    # total_lines = 0
    completed_lines = 0
    completed = set()
    if os.path.exists(output_file_path) and os.path.getsize(output_file_path) > 0:
        logging.info("Resuming: loading completed IDs")
        with open(output_file_path, "r", encoding="utf-8", errors='replace') as f:
            for line in f:
                try:
                    # total_lines += 1
                    obj = json.loads(line)
                    cid = obj["id"]
                    if cid is not None:
                        completed.add(cid)
                        completed_lines += 1
                except:
                    print(f"line: {line}")
                    continue
        logging.info(f"Total lines in input file: {total_lines}")
        total_lines = total_lines - completed_lines
        logging.info(f"Loaded {len(completed)} completed IDs, running for {total_lines}")


    global global_pbar
    global_pbar = tqdm(total=total_lines, desc="Overall progress")

    # os._exit(0)
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                obj = json.loads(line)
                if obj.get(id_field) not in completed:
                    text_chunk.append(obj)
            except json.JSONDecodeError as e:
                logging.error(f"Skipping invalid JSON line: {e}")
                continue


            if len(text_chunk) >= chunk_size:
                yield text_chunk
                text_chunk = []
        if text_chunk:
            yield text_chunk


# Function to create string tensor for input
def get_string_tensor(string_values, tensor_name):
    arr = np.array(string_values, dtype="object")
    tensor = http_client.InferInput(tensor_name, arr.shape, np_to_triton_dtype(arr.dtype))
    tensor.set_data_from_numpy(arr)
    return tensor


# Prepare input for translation
def get_translation_input(texts, src_lang, tgt_lang):
    return [
        get_string_tensor([[t] for t in texts], "INPUT_TEXT"),
        get_string_tensor([[src_lang]] * len(texts), "INPUT_LANGUAGE_ID"),
        get_string_tensor([[tgt_lang]] * len(texts), "OUTPUT_LANGUAGE_ID"),
    ]


# Clean and chunk text
def clean_and_chunk_text(text, max_words=200):
    text = re.sub(r'[^\x00-\x7F]+', '', text)
    sentences = nltk.sent_tokenize(text)
    chunks, current = [], []
    for sent in sentences:
        words = sent.split()
        if not words:
            continue
        if len(current) + len(words) > max_words:
            chunks.append(' '.join(current))
            current = []
        current.extend(words)
    if current:
        chunks.append(' '.join(current))
    return chunks


# Translate and reassemble
def translate_and_reassemble_text(client, text, src_lang, tgt_lang):
    if not text:
        return ""
    # Ensure text is a str
    if not isinstance(text, str):
        try:
            text = json.dumps(text, ensure_ascii=False)
        except Exception:
            text = str(text)

    chunks = clean_and_chunk_text(text)
    translations = []
    for i in range(0, len(chunks), 64):
        batch = chunks[i:i+64]
        inputs = get_translation_input(batch, src_lang, tgt_lang)
        output0 = http_client.InferRequestedOutput("OUTPUT_TEXT")
        try:
            # Triton expects timeout as an integer (seconds)
            resp = client.infer(
                "nmt", inputs=inputs, outputs=[output0],
                headers=HTTP_HEADERS, timeout=1000000000
            )
            out = resp.as_numpy('OUTPUT_TEXT').tolist()
            # decode bytes -> str
            translations.extend([c[0].decode('utf-8') for c in out])
        except Exception as e:
            logging.error(e)
    return ' '.join(translations)


# Writer thread
def writer_thread_func(q, file_path):
    with open(file_path, "a", encoding="utf-8") as f:
        count = 0
        while True:
            item = q.get()
            if item is None:
                q.task_done()
                break
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
            if count % 1000 == 0:
                print(f"Writer thread: {count} items written so far.")
            q.task_done()
        print(f"Writer thread: finished writing {count} items.")


# Process a batch of records
def process_and_append_batch(idx, records, id_field, translate_fields, copy_fields, src_lang, tgt_lang, q, args):
    if ENABLE_SSL:
        import gevent.ssl
        client = http_client.InferenceServerClient(
            url=ENDPOINT_URL, verbose=False, ssl=True,
            ssl_context_factory=gevent.ssl._create_default_https_context
        )
    else:
        client = http_client.InferenceServerClient(url=ENDPOINT_URL, verbose=False)


    def get_nested_value(obj, path):
        """Safely get a nested value using a dotted or indexed path (e.g. input[0].content)."""
        parts = re.split(r'\.|\[|\]', path)
        parts = [p for p in parts if p]
        value = obj
        try:
            for p in parts:
                if isinstance(value, list) and p.isdigit():
                    value = value[int(p)]
                elif isinstance(value, dict):
                    value = value.get(p)
                else:
                    # can't descend further
                    return ""
            # If value is complex, return its JSON string
            if value is None:
                return ""
            if isinstance(value, (dict, list)):
                return json.dumps(value, ensure_ascii=False)
            return str(value)
        except Exception:
            return ""


    def set_nested_translation(obj, path, translated_value):
        """Insert translated value next to target field, preserving structure."""
        parts = re.split(r'\.|\[|\]', path)
        parts = [p for p in parts if p]
        try:
            target = obj
            for p in parts[:-1]:
                # if numeric index
                if p.isdigit():
                    idx = int(p)
                    # ensure list size
                    if not isinstance(target, list):
                        return
                    if idx >= len(target):
                        return
                    target = target[idx]
                else:
                    if not isinstance(target, dict):
                        # create dict to allow insertion
                        return
                    if p not in target or target[p] is None:
                        target[p] = {}
                    target = target[p]
            last = parts[-1]
            if isinstance(target, dict):
                target[last + "_translated"] = translated_value
            elif isinstance(target, list) and last.isdigit():
                li_idx = int(last)
                if 0 <= li_idx < len(target):
                    target[li_idx] = translated_value
        except Exception as e:
            logging.error(f"Failed to insert translation for path '{path}': {e}")


    for rec in records:
        rec_id = rec.get(id_field)
        if rec_id in already_done:
            if global_pbar:
                global_pbar.update(1)
            continue


        try:
            # Start with a deep copy so we preserve nested structures
            if copy_fields:
                # If explicit copy_fields provided, copy only them + id_field
                new_rec = {}
                for fld in copy_fields:
                    if fld in rec:
                        new_rec[fld] = copy.deepcopy(rec[fld])
                new_rec[id_field] = rec_id
            else:
                # Default behavior: copy ALL fields except those listed in translate_fields
                new_rec = {}
                for k, v in rec.items():
                    if k not in translate_fields:
                        new_rec[k] = copy.deepcopy(v)
                # Ensure id_field present
                if id_field not in new_rec and rec_id is not None:
                    new_rec[id_field] = rec_id


            # Translate each requested field (read from original rec to preserve source)
            for fld in translate_fields:
                value = get_nested_value(rec, fld)
                translated = translate_and_reassemble_text(client, value, args.src_lang, tgt_lang)
                # Insert nested translated field into the copied record
                set_nested_translation(new_rec, fld, translated)
                # Also store a top-level copy for convenience
                sanitized = fld.replace('.', '_').replace('[', '_').replace(']', '')
                new_rec[f"{sanitized}_translated"] = translated


            q.put(new_rec)
            if global_pbar:
                global_pbar.update(1)


        except Exception as e:
            logging.error(f"Error translating record {rec_id}: {e}")
            log_dir = os.path.join(os.path.dirname(args.output_file_path), 'log')
            os.makedirs(log_dir, exist_ok=True)
            with open(os.path.join(log_dir, f"fail_{tgt_lang}.txt"), 'a') as lf:
                lf.write(f"{rec_id}\n")


# Process and save chunks
def process_and_save_in_chunks(args, tgt_lang, output_file_path):
    global already_done, global_pbar
    already_done = set()

    translate_fields = [f.strip() for f in args.translate_fields.split(',') if f.strip()]
    # Keep copy_fields optional: if empty -> COPY ALL except translate_fields
    copy_fields = [f.strip() for f in args.copy_fields.split(',') if f.strip()] if getattr(args, "copy_fields", None) else []

    # Update args for this target language
    args.tgt_lang = tgt_lang
    args.output_file_path = output_file_path

    for i, chunk in enumerate(extract_text_from_jsonl(
        args.input_file_path, output_file_path, args.id_field
    )):
        batches = [chunk[j:j+args.batch_size] for j in range(0, len(chunk), args.batch_size)]
        q = queue.Queue()
        writer = threading.Thread(target=writer_thread_func, args=(q, output_file_path))
        writer.start()
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(1, len(batches))) as executor:
            futures = [executor.submit(
                process_and_append_batch, idx+1, b,
                args.id_field, translate_fields,
                copy_fields, args.src_lang, tgt_lang,
                q, args
            ) for idx, b in enumerate(batches)]
            for future in concurrent.futures.as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    logging.error(f"Batch error: {e}")
        q.put(None)
        writer.join()
        logging.info(f"Chunk-{i} completed for language {tgt_lang}")

    if global_pbar:
        global_pbar.close()
        global_pbar = None


# Main entry
def main():
    global already_done, global_pbar
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file_path", required=True)
    parser.add_argument("--output_dir", required=True, help="Base output directory")
    parser.add_argument("--src_lang", default="en")
    parser.add_argument("--tgt_langs", required=True, help="Comma-separated list of target languages (e.g., 'mr,hi,ta')")
    parser.add_argument("--id_field", default="id", help="JSON key for unique ID")
    parser.add_argument(
        "--translate_fields", required=True,
        help="Comma-separated list of JSON fields to translate"
    )
    parser.add_argument(
        "--copy_fields", required=False, default="",
        help="(Optional) Comma-separated list of JSON fields to include without translation. If omitted, all fields except translate_fields will be copied."
    )
    parser.add_argument("--batch_size", type=int, default=100)
    args = parser.parse_args()

    # Parse target languages
    tgt_langs = [lang.strip() for lang in args.tgt_langs.split(',') if lang.strip()]

    # Get base filename from input
    input_filename = os.path.basename(args.input_file_path)
    base_name = os.path.splitext(input_filename)[0]

    print(f"\n{'='*80}")
    print(f"Starting multi-language translation")
    print(f"Input: {args.input_file_path}")
    print(f"Output directory: {args.output_dir}")
    print(f"Source language: {args.src_lang}")
    print(f"Target languages: {', '.join(tgt_langs)}")
    print(f"Translating fields: {args.translate_fields}")
    print(f"Copying fields: {args.copy_fields if args.copy_fields else '(all except translate_fields)'}")
    print(f"{'='*80}\n")

    # Process each target language
    for idx, tgt_lang in enumerate(tgt_langs, 1):
        print(f"\n{'='*80}")
        print(f"Processing language {idx}/{len(tgt_langs)}: {tgt_lang}")
        print(f"{'='*80}\n")

        # Create language-specific output directory
        lang_output_dir = os.path.join(args.output_dir, tgt_lang)
        os.makedirs(lang_output_dir, exist_ok=True)

        # Create output file path
        output_file_path = os.path.join(lang_output_dir, f"{base_name}_{tgt_lang}.jsonl")

        logging.info(f"Starting translation to {tgt_lang}")
        logging.info(f"Output file: {output_file_path}")

        # Process this language
        lang_start_time = time.time()
        process_and_save_in_chunks(args, tgt_lang, output_file_path)
        lang_end_time = time.time()
        lang_duration = lang_end_time - lang_start_time

        logging.info(f"Completed {tgt_lang} in {lang_duration:.2f}s")
        print(f"\n{'='*80}")
        print(f"Completed {tgt_lang} - Output: {output_file_path}")
        print(f"Time taken: {lang_duration:.2f}s")
        print(f"{'='*80}\n")

    end = time.time()
    total = end - start_time
    print(f"\n{'='*80}")
    print(f"ALL TRANSLATIONS COMPLETED")
    print(f"Total languages processed: {len(tgt_langs)}")
    print(f"Total time: {total:.2f}s")
    print(f"Completed at {get_current_time()}")
    print(f"{'='*80}\n")
    logging.info(f"All translations completed at {get_current_time()} in {total:.2f}s")


if __name__ == "__main__":
    main()
