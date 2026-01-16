import json
import networkx as nx
import torch
import pandas as pd
import os
from data import QADataset
import utils
import yaml
import argparse
from tqdm import tqdm
import multiprocessing
import logging
import math
from openai import OpenAI
import numpy as np

total_cost = 0.0

class DashScopeEmbeddingWrapper:
    def __init__(self):
        # 请确保环境变量 DASHSCOPE_API_KEY 已设置
        api_key = ###
        if not api_key:
            # 你也可以在这里硬编码: api_key = "sk-xxxx"
            raise ValueError("Environment variable DASHSCOPE_API_KEY not found.")
            
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        self.model_name = "text-embedding-v4"

    def encode(self, sentences, convert_to_tensor=False, **kwargs):
        """
        模拟 SentenceTransformer 的 encode 方法
        """
        # 如果输入是单个字符串，包装成列表
        is_single = False
        if isinstance(sentences, str):
            sentences = [sentences]
            is_single = True

        # API 调用 (注意：如果列表很长，这里可能需要分批处理，
        # 但 reasoning_generation 通常是一次处理少量文本)
        try:
            resp = self.client.embeddings.create(
                model=self.model_name,
                input=sentences
            )
            # 提取向量，按索引排序确保顺序一致
            data = sorted(resp.data, key=lambda x: x.index)
            embeddings = [d.embedding for d in data]
            
            # 转换为 numpy 数组或 tensor 以匹配原有逻辑
            embeddings = np.array(embeddings, dtype=np.float32)
            
            if convert_to_tensor:
                embeddings = torch.tensor(embeddings)
                
            if is_single:
                return embeddings[0]
            return embeddings

        except Exception as e:
            print(f"API Embedding Error: {e}")
            # 出错时返回零向量防止程序崩溃
            return np.zeros((len(sentences), 1024)) # 注意维度可能需要根据v4模型调整

    def similarity(self, query_embeddings, corpus_embeddings):
        """
        计算两个嵌入向量（或矩阵）之间的余弦相似度。
        模仿 sentence_transformers.util.cos_sim 的行为
        """
        import torch.nn.functional as F
        
        # 1. 确保输入是 PyTorch Tensor
        if not isinstance(query_embeddings, torch.Tensor):
            query_embeddings = torch.tensor(query_embeddings)
        if not isinstance(corpus_embeddings, torch.Tensor):
            corpus_embeddings = torch.tensor(corpus_embeddings)

        # 2. 确保输入在 CPU 上（除非你想用 GPU）
        # 如果你的代码其他部分用到了 cuda，这里可能需要 .to(device)
        # 但通常 API 返回的数据在 CPU，所以这里默认 CPU 计算
        
        # 3. 维度对齐：确保是 2D 矩阵 [batch_size, dimension]
        if len(query_embeddings.shape) == 1:
            query_embeddings = query_embeddings.unsqueeze(0)
        if len(corpus_embeddings.shape) == 1:
            corpus_embeddings = corpus_embeddings.unsqueeze(0)

        # 4. 归一化 (Normalize)
        query_norm = F.normalize(query_embeddings, p=2, dim=1)
        corpus_norm = F.normalize(corpus_embeddings, p=2, dim=1)

        # 5. 矩阵乘法计算相似度 (Dot Product)
        # 结果形状: [query_count, corpus_count]
        return torch.mm(query_norm, corpus_norm.transpose(0, 1))



def reasoning_generation(question,          # original question
                            answer,             # original answer
                            kg,
                            emb_model,
                            nodeemb_dict,
                            topK_reasoning_paths = 3,
                            max_path_number_per_group = 50,
                            temperature = 0.0,
                            max_tokens = 5000,
                            engine="qwen",
                            filter_path=False):
    answer_prompt2 = """ 
    You are an expert in the organic solar cells domain.
Given a organic solar cells question, a set of reasoning paths, and a provided answer, your task is to reason step by step as if you are independently determining the possible reasoning paths and deriving the correct answer without prior knowledge of the given answer.

1. Explore the question and pretend to generate multiple plausible reasoning paths. If any of the provided paths seem useful, incorporate them naturally as if you discovered them yourself.
2. If none of the given paths seem relevant or correct, ignore them and generate your own reasoning approach based on your expertise.
3. Analyze and evaluate the reasoning paths carefully, expanding on the most relevant ones to construct a logical, well-supported explanation.
4. Do not mention the existence of predefined reasoning paths or the provided answer in your response.
5. Do not assume the given answer is correct. Instead, determine the answer solely based on your reasoning.
6. If your final conclusion contradicts the given answer, acknowledge potential discrepancies (e.g., "Wait, there might be something wrong") and refine your response accordingly.

Input:
Question: {question}
Answer: {answer}
Paths: {paths}
Output:
Finding reasoning paths:
(you "discover" potential reasoning paths yourself by using the given paths if useful or generating your own if not. It should be concise as a list of paths)
Reasoning Process:
(Step-by-step reasoning process, do not assume the given answer is correct and do not mention the existence of answer.)
Conclusion:
(The final answer derived from your reasoning.)

"""
    # logger.info(f"Total API cost so far (accumulated in run_llm calls): {utils.api_total_cost}")
    reformat_result = utils.QA_reformat_with_entity_extraction(question, answer, kg, emb_model, nodeemb_dict)
    print('finish QA_reformat_with_entity_extraction')
    reformat_result = utils.get_json_from_generated_text(reformat_result)
    print('finish get_json_from_generated_text')
    reformat_question, question_entities = reformat_result["description"]["text"], reformat_result["description"]["entities"]
    reformat_answer, result_entities = reformat_result["conclusion"]["text"], reformat_result["conclusion"]["entities"]
    
    logger.info(f"Reformated question: {reformat_question}")
    logger.info(f"Question entities: {question_entities}")
    logger.info(f"Reformated answer: {reformat_answer}")
    logger.info(f"Result entities: {result_entities}")
    
    path_all = []
    for q_entity in question_entities:
        for a_entity in result_entities:
            try:
                path_all+= list(nx.all_shortest_paths(G, q_entity.lower(), a_entity.lower()))
            except Exception as e:
                logger.info(f"Error type: {type(e).__name__}")
                if type(e).__name__ == 'NodeNotFound':
                    logger.info(q_entity.lower())
                    logger.info(a_entity.lower())
    logger.info(f"the number of extracted pathes are: {len(path_all)}")
    if len(path_all) == 0:
        logger.info("No reasoning path found, can not generate reasoning.")
        return "No reasoning path. Can not find path in KG."
    if filter_path:
        path_all = utils.path_sampling(path_all = path_all,
                                    question = question,
                                    answer = answer,
                                    topK_reasoning_paths = topK_reasoning_paths,
                                    max_path_number_per_group = max_path_number_per_group,
                                    logger = logger)
    # if len of output_text is too long, return no reasoning path
    elif len(output_text) > max_tokens:
        return "No reasoning path. Too many paths." 
    output_text = '\n'.join([str(idx+1) + ':' + '->'.join(inner_list) for idx,inner_list in enumerate(path_all)])
    logger.info(f"reasoning paths used: {output_text}")
    prompt = answer_prompt2.format(question = reformat_question,answer = reformat_answer , paths=output_text)
    result = utils.run_llm(prompt,temperature,max_tokens,engine)
    
    if result == "openai error, retry":
        return "No reasoning path. Unknown openai error."
    return result

def worker_init(new_dataset, new_G, new_primekg, new_emb_model, new_nodeemb_dict, dataset_name):
    global logger, dataset, G, primekg, emb_model, nodeemb_dict
    # Each worker sets up its own logger.
    logger = utils.init_logger(name=f"{dataset_name}_{os.getpid()}")
    dataset = new_dataset
    G = new_G
    primekg = new_primekg
    emb_model = new_emb_model
    nodeemb_dict = new_nodeemb_dict
    
# ----------------------------------
# Worker function to process one sample.
# ----------------------------------
def process_sample(sample_id):
    global dataset, logger, G, primekg, emb_model, nodeemb_dict
    sample = dataset[sample_id]
    question = sample['question']
    answer = sample['answer']
    comparing_reasoning = sample['comparison']
    options = sample['options']
    
    logger.info(f"Processing sample id {sample_id}.")

    reason = reasoning_generation(question, answer, G, emb_model, nodeemb_dict, filter_path=True)
    logger.info(f"Finished sample id {sample_id} with reasoning: {reason}")
    return {
        "id": sample_id,
        "question": question,
        "reasoning": reason,
        "answer": answer,
        "options": options
    }

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="OSCQA")
    parser.add_argument("--sample", type=int, default=2)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=1)
    
    args = parser.parse_args()  # 这里需要加上这一行
    
    object_dataset_name = args.dataset
    test_samples = args.sample
    
    with open('C:/Users/betty/Desktop/有机太阳能电池QAcode/configs/dataset_configs.yml', 'r') as f:
        dataset_configs = yaml.safe_load(f)
        # get all the dataset names
        dataset_names = dataset_configs.keys()
    assert object_dataset_name in dataset_names
    
    log_dir = 'C:/Users/betty/Desktop/有机太阳能电池QAcode/src/data_generation/logs'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)  # 创建文件夹

    logger = utils.init_logger(name=object_dataset_name)
    logger.info("Start reasoning generation for dataset: " + object_dataset_name)
    
    dataset = QADataset(**dataset_configs[object_dataset_name])
    
    primekg = pd.read_csv('C:/Users/betty/Desktop/有机太阳能电池QAcode/src/data_generation/data/OSCKG.csv', low_memory=False,encoding='utf-8-sig')
    selected_columns_list = primekg[['x_name','display_relation','y_name']].values.tolist()
    G = utils.build_graph(selected_columns_list)

    #emb_model = SentenceTransformer("m3rg-iitd/matscibert")
    logger.info("Initializing DashScope Embedding Wrapper...")
    emb_model = DashScopeEmbeddingWrapper()
    
    #generate node embeddings first if not exist
    utils.generate_node_embeddings(knowledge_graph_path = 'C:/Users/betty/Desktop/有机太阳能电池QAcode/src/data_generation/data/OSCKG.csv')
    nodeemb_dict = torch.load('node_embeddings1.pt')

#output_dir = "/root/autodl-tmp/MedReason/results"
#os.makedirs(output_dir, exist_ok=True)
#result_file_name = f"{output_dir}/{object_dataset_name}_{args.start_idx}_{end_idx}.jsonl"
        
    # ensure results directory exists
    if not os.path.exists('./results'):
        os.makedirs('./results')
        
    
    test_samples = min(len(dataset) - args.start_idx, test_samples)
    if test_samples <= 0:
        logger.info("No samples to process.")
        exit()
        
    end_idx = args.start_idx + test_samples
        
    result_file_name = f"./results/{object_dataset_name}_{args.start_idx}_{end_idx}.jsonl"
    if args.batch_size == 1:
        with open(result_file_name, 'w', encoding='utf-8') as f:
            for ids in tqdm(range(args.start_idx, args.start_idx + test_samples)):
                logger.info(f"Processing {ids}th sample.")
        
                # unify the dataloading interface
                sample = dataset[ids]
                question = sample['question']
                answer = sample['answer']
                comparing_reasoning = sample['comparison']
                options = sample['options']
                logger.info(f"Question: {question}")
                logger.info(f"Answer: {answer}")
                try:
                    reason = reasoning_generation(question, answer, primekg, emb_model, nodeemb_dict, filter_path=True)
                except Exception as e:
                    reason = "No reasoning path found. Error: " + str(e)
        
                logger.info(f"Reasoning: {reason}")
                data_list = {"id": ids, "question": question, "reasoning": reason, "huatuo": comparing_reasoning, "answer": answer, "options": options} 
        
                f.write(json.dumps(data_list, ensure_ascii=False) + "\n")
    else:
        with multiprocessing.Pool(
            processes=args.batch_size,
            initializer=worker_init,
            initargs=(dataset, G, primekg, emb_model, nodeemb_dict, object_dataset_name)
        ) as pool, open(result_file_name, 'w', encoding='utf-8') as f:
            results = list(tqdm(pool.imap(process_sample, range(test_samples)), total=test_samples))
            for res in results:
                f.write(json.dumps(res,ensure_ascii=False) + "\n")
        
    