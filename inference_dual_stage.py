#!/usr/bin/env python3
"""双阶段 TrafficLLM 推理：Stage1 任务理解 -> Stage2 任务特定流量分类。"""
import json
import os

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(ROOT, "config.json")

PREPROMPTS = {
    "MTD": "Given the following traffic data <packet> that contains protocol fields, traffic features, and "
           "payloads. Please conduct the ENCRYPTED MALWARE DETECTION TASK to determine which application "
           "category the encrypted beign or malicious traffic belongs to. The categories include 'BitTorrent, "
           "FTP, Facetime, Gmail, MySQL, Outlook, SMB, Skype, Weibo, WorldOfWarcraft,Cridex, Geodo, Htbot, Miuref, "
           "Neris, Nsis-ay, Shifu, Tinba, Virut, Zeus'.\n",
    "BND": "Given the following traffic data <packet> that contains protocol fields, traffic features, "
           "and payloads. Please conduct the BOTNET DETECTION TASK to determine which type of network the "
           "traffic belongs to. The categories include 'IRC, Neris, RBot, Virut, normal'.\n",
    "WAD": "Classify the given HTTP request into benign and malicious categories. Each HTTP request will consist "
           "of three parts: method, URL, and body, presented in JSON format. If a web attack is detected in an "
           "HTTP request, please output an 'exception'. Only output 'malicious' or 'benign', no additional output "
           "is required. The given HTTP request is as follows:\n",
    "AAD": "Classify the given HTTP request into normal and abnormal categories. Each HTTP request will consist "
           "of three parts: method, URL, and body, presented in JSON format. If a web attack is detected in an "
           "HTTP request, please output an 'exception'. Only output 'abnormal' or 'normal', no additional output "
           "is required. The given HTTP request is as follows:\n",
    "EVD": "Given the following traffic data <packet> that contains protocol fields, traffic features, "
           "and payloads. Please conduct the encrypted VPN detection task to determine which behavior or "
           "application category the VPN encrypted traffic belongs to. The categories include 'aim, bittorrent, "
           "email, facebook, ftps, hangout, icq, netflix, sftp, skype, spotify, vimeo, voipbuster, youtube'.\n",
    "TBD": "Given the following traffic data <packet> that contains protocol fields, traffic features, and "
           "payloads. Please conduct the TOR BEHAVIOR DETECTION TASK to determine which behavior or application "
           "category the traffic belongs to under the Tor network. The categories include 'audio, browsing, chat, "
           "file, mail, p2p, video, voip'.\n",
}


def load_model(model, ptuning_path):
    """加载 prefix-tuning (PEFT) 权重到模型。"""
    if ptuning_path is not None:
        prefix_state_dict = torch.load(
            os.path.join(ptuning_path, "pytorch_model.bin"), map_location="cpu"
        )
        new_prefix_state_dict = {}
        for k, v in prefix_state_dict.items():
            if k.startswith("transformer.prefix_encoder."):
                new_prefix_state_dict[k[len("transformer.prefix_encoder."):]] = v
        model.transformer.prefix_encoder.load_state_dict(new_prefix_state_dict)

        model = model.half().cuda()
        model.transformer.prefix_encoder.float()
    return model


def prompt_processing(prompt):
    """拆分自然语言指令与流量数据。"""
    instruction_text = prompt.split("<packet>")[0]
    traffic_data = "<packet>" + "<packet>".join(prompt.split("<packet>")[1:])
    return instruction_text, traffic_data


def preprompt(task, traffic_data):
    if task == "AAD":
        return PREPROMPTS[task] + traffic_data.split("<packet>:")[1]
    return PREPROMPTS[task] + traffic_data


def main(config=CONFIG_PATH, prompt=None, instruction=None):
    """双阶段推理入口（与官方 inference.py 的 CLI 参数一致）。

    config:     config.json 路径（官方 CLI 用 --config=）
    prompt:     带 <packet> 标记的完整输入（自然语言指令 + 原始流量数据）。
                注意：此处传入的流量数据应是**未含任务 preprompt** 的原始数据，
                preprompt 会由 preprompt() 统一拼接。
    instruction: Stage1 使用的自然语言指令（不含流量数据）。
                 若未给出，则从 prompt 的 <packet> 之前的部分截取。
    """
    config_path = config
    with open(config_path, "r", encoding="utf-8") as fin:
        config = json.load(fin)

    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], trust_remote_code=True)
    model_config = AutoConfig.from_pretrained(
        config["model_path"], trust_remote_code=True, pre_seq_len=128
    )
    model = AutoModel.from_pretrained(
        config["model_path"], config=model_config, trust_remote_code=True
    )

    instruction_text, traffic_data = prompt_processing(prompt)
    if instruction is not None:
        instruction_text = instruction

    # Stage 1: 任务理解（自然语言指令 -> 任务名）
    ptuning_path = os.path.join(config["peft_path"], config["peft_set"]["NLP"])
    model_nlp = load_model(model, ptuning_path).eval()
    response, _ = model_nlp.chat(tokenizer, instruction_text, history=[])
    print(f"[Stage1] 任务理解: {response}")

    # Stage 2: 任务特定流量学习
    task = config["tasks"].get(response)
    if task is None:
        print(f"[Stage2] 未匹配的任务: {response!r}，可用任务: {list(config['tasks'])}")
        return response
    print(f"[Stage2] 选定任务: {task} -> {config['peft_set'][task]}")
    ptuning_path = os.path.join(config["peft_path"], config["peft_set"][task])
    model_downstream = load_model(model, ptuning_path).eval()
    traffic_prompt = preprompt(task, traffic_data)
    response, _ = model_downstream.chat(tokenizer, traffic_prompt, history=[])
    print(f"[Result] 分类结果: {response}")
    return response


if __name__ == "__main__":
    import fire

    fire.Fire(main)
