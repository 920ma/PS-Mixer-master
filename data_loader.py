import numpy as np
import torch
import pickle
# from transformers import *
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer
from create_dataset import MOSI, MOSEI, UR_FUNNY, PAD , get_iemoloader
from collections import defaultdict

path = r"C:\Users\HP\Documents\myz\bert_base"
bert_tokenizer = BertTokenizer.from_pretrained(path)
bert_tokenizer.model_max_length = 512  # 或者你希望的其他合适值



class MSADataset(Dataset):
    def __init__(self, config):
        # Fetch dataset
        if "mosi" in str(config.data_dir).lower():
            dataset = MOSI(config)
        elif "mosei" in str(config.data_dir).lower():
            dataset = MOSEI(config)
        elif "ur_funny" in str(config.data_dir).lower():
            dataset = UR_FUNNY(config)
        elif "iemocap" in str(config.data_dir).lower():  # 添加IEMOCAP判断
            # IEMOCAP返回的是一个特殊结构：(dataloaders, dims, splits, seq_lens)
            iemocap_data = get_iemoloader(config)
            print("IEMOCAP dataset", iemocap_data)
            # 根据mode选择对应的dataloader
            if config.mode == 'train':
                self.iemocap_loader = iemocap_data[0]['train']
            elif config.mode == 'valid':
                self.iemocap_loader = iemocap_data[0]['valid']
            elif config.mode == 'test':
                self.iemocap_loader = iemocap_data[0]['test']
            
            # 设置特征维度
            config.visual_size = iemocap_data[1][2]  # 342
            config.acoustic_size = iemocap_data[1][1]  # 130
            
            # 创建一个空的word2id和pretrained_emb
            self.word2id = {}
            self.pretrained_emb = None
            
            # 直接返回，不执行后续代码
            return
        else:
            print("Dataset not defined correctly")
            exit()
            
        # 非IEMOCAP数据集的处理
        self.data, self.word2id, self.pretrained_emb = dataset.get_data(config.mode)
        self.len = len(self.data)
        self.label = np.abs(np.array(self.data,dtype=object)[:, 1])

        config.visual_size = self.data[0][0][1].shape[1]
        config.acoustic_size = self.data[0][0][2].shape[1]

        config.word2id = self.word2id
        config.pretrained_emb = self.pretrained_emb

    def __getitem__(self, index):
        # 这个方法不会被IEMOCAP使用，因为我们直接使用IEMOCAP的dataloader
        return self.data[index]

    def __len__(self):
        # 这个方法不会被IEMOCAP使用，因为我们直接使用IEMOCAP的dataloader
        return self.len


def get_loader(config, shuffle=True):
    """Load DataLoader of given DialogDataset"""
    # 对于IEMOCAP，直接返回预先构建好的dataloader，但先设置必要的配置参数
    if "iemocap" in str(config.data_dir).lower():
        iemocap_data = get_iemoloader(config)
        
        # 设置特征维度 - 这是关键修复
        config.visual_size = iemocap_data[1][2]  # 342
        config.acoustic_size = iemocap_data[1][1]  # 130
        config.word2id = {}
        config.pretrained_emb = None
        
        if config.mode == 'train':
            return iemocap_data[0]['train']
        elif config.mode == 'valid':
            return iemocap_data[0]['valid']
        elif config.mode == 'test':
            return iemocap_data[0]['test']
    
    # 非IEMOCAP数据集的处理
    else:
        dataset = MSADataset(config)
        print(config.mode)
        config.data_len = len(dataset)

        def collate_fn(batch):
            '''
            Collate functions assume batch = [Dataset[i] for i in index_set]
            '''
            # for later use we sort the batch in descending order of length
            batch = sorted(batch, key=lambda x: x[0][0].shape[0], reverse=True)
            # get the data out of the batch - use pad sequence util functions from PyTorch to pad things

            labels = torch.cat([torch.from_numpy(sample[1]) for sample in batch], dim=0)
            sentences = pad_sequence([torch.LongTensor(sample[0][0]) for sample in batch], padding_value=PAD)
            visual = pad_sequence([torch.FloatTensor(sample[0][1]) for sample in batch])
            acoustic = pad_sequence([torch.FloatTensor(sample[0][2]) for sample in batch])

            ## BERT-based features input prep

            SENT_LEN = sentences.size(0)
            # Create bert indices using tokenizer

            bert_details = []
            for sample in batch:
                # 修改这一行，确保处理NumPy数组
                text = " ".join([str(word) if isinstance(word, np.ndarray) else word for word in sample[0][3]])
                
                # 或者更安全的方式
                # words_list = sample[0][3]
                # text_items = []
                # for word in words_list:
                #     if isinstance(word, np.ndarray):
                #         text_items.append(str(word))
                #     elif isinstance(word, bytes):
                #         text_items.append(word.decode('utf-8'))
                #     else:
                #         text_items.append(str(word))
                # text = " ".join(text_items)
                
                encoded_bert_sent = bert_tokenizer.encode_plus(
                    text, max_length=SENT_LEN + 2, add_special_tokens=True, pad_to_max_length=True, truncation=True)
                bert_details.append(encoded_bert_sent)

            # Bert things are batch_first
            bert_sentences = torch.LongTensor([sample["input_ids"] for sample in bert_details])
            bert_sentence_types = torch.LongTensor([sample["token_type_ids"] for sample in bert_details])
            bert_sentence_att_mask = torch.LongTensor([sample["attention_mask"] for sample in bert_details])

            # lengths are useful later in using RNNs
            lengths = torch.LongTensor([sample[0][0].shape[0] for sample in batch])

            return visual, acoustic, labels, lengths, bert_sentences, bert_sentence_types, bert_sentence_att_mask

        data_loader = DataLoader(
            dataset=dataset,
            batch_size=config.batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn)

        return data_loader