import requests
from requests.auth import HTTPBasicAuth
from run_content.file_handle import stream_jsonl, write_jsonl
import time
from base64 import b64encode
from openai.resources.chat.completions import Stream
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from run_content.HumanEval_MBPP import run_chatgpt_code_task
from run_content.gsm8k_task import run_chatgpt_math_task
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_number", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--use_correction", type=int, default=0)
    parser.add_argument("--benchmark", type=str, default="HumanEval")
    parser.add_argument("--use_cot", action="store_true", help="Use the cot")
    parser.add_argument("--cot_repair", action="store_true", help="cot_repair")
    parser.add_argument("--model_name", type=str, default="Llama-2-7b-hf")
    parser.add_argument("--input_file", type=str, default="/mnt/code/users/wangshuai/human_eval/data/human_eval.jsonl")
    parser.add_argument("--out_file", type=str, default="/mnt/data/users/wangshuai/vllm_acceleration/llama2_humaneval_zero_shot_pass@1")
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = main()
    print('-------------------------------------------------------')
    print("task_number:", args.task_number)
    print("temperature:", args.temperature)
    print("benchmark:", args.benchmark)
    print("use_cot:", args.use_cot)
    print("cot_repair:", args.cot_repair)
    print("use_correction:", args.use_correction)
    print("model_name:", args.model_name)
    print("input_file:", args.input_file)
    print("out_file:", args.out_file)
    print('-------------------------------------------------------')
    if args.benchmark == "HumanEval" or args.benchmark == "MBPP":
        run_chatgpt_code_task(args)
    elif args.benchmark == "gsm8k":
        run_chatgpt_math_task(args)


