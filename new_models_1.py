import torch
import torch.nn as nn
from torch.nn.utils.rnn import  pack_padded_sequence, pad_packed_sequence
from transformers import BertModel,BertConfig
from transformers import BertModel, BertConfig
from einops.layers.torch import Rearrange
from MultiAttn import MultiAttnModel
from C_Attn import MLP_ATTN

# let's define a simple model that can deal with multimodal variable length sequence
class PS_Mixer(nn.Module):
    def __init__(self, config):
        super(PS_Mixer, self).__init__()
        self.config = config
        self.text_size = config.embedding_size
        self.visual_size = config.visual_size
        self.acoustic_size = config.acoustic_size
        self.input_sizes = input_sizes = [self.text_size, self.visual_size, self.acoustic_size]
        self.hidden_sizes = hidden_sizes = [int(self.text_size), int(self.visual_size), int(self.acoustic_size)]
        self.output_size = output_size = config.num_classes
        self.dropout_rate = dropout_rate = config.dropout
        self.activation = self.config.activation()
        self.tanh = nn.Tanh()

        rnn = nn.LSTM if self.config.rnncell == "lstm" else nn.GRU
        # defining modules - two layer bidirectional LSTM with layer norm in between

        # Initializing a BERT bert-base-uncased style configuration
        path = r"C:\Users\HP\Documents\myz\bert_base"
        # bert_tokenizer = BertTokenizer.from_pretrained(path)
        bertconfig = BertConfig.from_pretrained(path, output_hidden_states=True)
        self.bertmodel = BertModel.from_pretrained(path, config=bertconfig)

        self.vrnn1 = rnn(input_sizes[1], hidden_sizes[1], bidirectional=True)
        self.vrnn2 = rnn(2 * hidden_sizes[1], hidden_sizes[1], bidirectional=True)

        self.arnn1 = rnn(input_sizes[2], hidden_sizes[2], bidirectional=True)
        self.arnn2 = rnn(2 * hidden_sizes[2], hidden_sizes[2], bidirectional=True)

        ##########################################
        # mapping modalities to same sized space
        ##########################################

        self.project_t = nn.Sequential()
        self.project_t.add_module('project_t', nn.Linear(in_features=768, out_features=config.hidden_size))
        self.project_t.add_module('project_t_activation', self.activation)
        self.project_t.add_module('project_t_layer_norm', nn.LayerNorm(config.hidden_size))


        self.project_v = nn.Sequential()
        self.project_v.add_module('project_v',
                                  nn.Linear(in_features=hidden_sizes[1] * 4, out_features=config.hidden_size))
        self.project_v.add_module('project_v_activation', self.activation)
        self.project_v.add_module('project_v_layer_norm', nn.LayerNorm(config.hidden_size))

        self.project_a = nn.Sequential()
        self.project_a.add_module('project_a',
                                  nn.Linear(in_features=hidden_sizes[2] * 4, out_features=config.hidden_size))
        self.project_a.add_module('project_a_activation', self.activation)
        self.project_a.add_module('project_a_layer_norm', nn.LayerNorm(config.hidden_size))


        ##########################################
        # shared encoder
        ##########################################
        self.shared1 = nn.Sequential()
        self.shared1.add_module('shared_1', nn.Linear(in_features=config.hidden_size, out_features=config.hidden_size))
        self.shared1.add_module('shared_activation_1', nn.Sigmoid())

        self.shared2 = nn.Sequential()
        self.shared2.add_module('shared_2', nn.Linear(in_features=config.hidden_size, out_features=config.hidden_size))
        self.shared2.add_module('shared_activation_2', nn.Sigmoid())

        self.fusion1 = nn.Sequential()
        self.fusion1.add_module('fusion_layer_1', nn.Linear(in_features=self.config.hidden_size * 2,
                                                           out_features=6 * self.config.hidden_size, bias = False))
        self.fusion = nn.Sequential()
        self.fusion.add_module('fusion_layer_1_dropout', nn.Dropout(dropout_rate))
        self.fusion.add_module('fusion_layer_1_activation', self.activation)
        self.fusion.add_module('fusion_layer_3',
                               nn.Linear(in_features=6 * self.config.hidden_size, out_features=output_size, bias = False))

        self.tlayer_norm = nn.LayerNorm((hidden_sizes[0] * 2,))
        self.vlayer_norm = nn.LayerNorm((hidden_sizes[1] * 2,))
        self.alayer_norm = nn.LayerNorm((hidden_sizes[2] * 2,))

        self.MLP_Communicator1 = MLP_Communicator(self.config.hidden_size, 3, hidden_size=64, depth=1)
        self.MLP_Communicator2 = MLP_Communicator(self.config.hidden_size, 3, hidden_size=64, depth=1)

        self.batchnorm = nn.BatchNorm1d(3, affine=False)
        
        # ----------------------
        # self.batchnorm1 = nn.BatchNorm1d(1, affine=False)
        self.multiattn = MultiAttnModel(6,128,4,1024,0)
        self.mlp_attn = MLP_ATTN(6,128,4,1024,0)
        # 添加极性分类器 - 用于预测情感正负和中性（3分类）
        self.polar_classifier = nn.Sequential(
            nn.Linear(in_features=config.hidden_size, out_features=config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(in_features=config.hidden_size // 2, out_features=2)  # 2个类别：负类、其他
        )
        
        # 如果需要归一化极性向量
        self.polar_vector_norm_layer = nn.Linear(in_features=config.hidden_size, out_features=1)


        # encoder_layer1 = nn.TransformerEncoderLayer(d_model=self.config.hidden_size, nhead=2)
        # self.transformer_encoder1 = nn.TransformerEncoder(encoder_layer1, num_layers=1)
        # encoder_layer2 = nn.TransformerEncoderLayer(d_model=self.config.hidden_size, nhead=2)
        # self.transformer_encoder2 = nn.TransformerEncoder(encoder_layer2, num_layers=1)

    def extract_features(self, sequence, lengths, rnn1, rnn2, layer_norm):
        # 保证lengths为CPU上的一维int64张量
        if lengths.is_cuda:
            lengths = lengths.cpu()
        lengths = lengths.long().view(-1)
        packed_sequence = pack_padded_sequence(sequence, lengths)

        if self.config.rnncell == "lstm":
            packed_h1, (final_h1, _) = rnn1(packed_sequence)
        else:
            packed_h1, final_h1 = rnn1(packed_sequence)

        padded_h1, _ = pad_packed_sequence(packed_h1)
        normed_h1 = layer_norm(padded_h1)
        packed_normed_h1 = pack_padded_sequence(normed_h1, lengths)

        if self.config.rnncell == "lstm":
            _, (final_h2, _) = rnn2(packed_normed_h1)
        else:
            _, final_h2 = rnn2(packed_normed_h1)

        return final_h1, final_h2


    def alignment(self, visual, acoustic, lengths, bert_sent, bert_sent_type, bert_sent_mask):

        batch_size = lengths.shape[0]

        bert_output = self.bertmodel(input_ids=bert_sent,
                                     attention_mask=bert_sent_mask,
                                     token_type_ids=bert_sent_type)

        bert_output = bert_output[0]

        # masked mean
        masked_output = torch.mul(bert_sent_mask.unsqueeze(2), bert_output)
        mask_len = torch.sum(bert_sent_mask, dim=1, keepdim=True)
        bert_output = torch.sum(masked_output, dim=1, keepdim=False) / mask_len

        utterance_text = bert_output

        # extract features from visual modality
        final_h1v, final_h2v = self.extract_features(visual, lengths, self.vrnn1, self.vrnn2, self.vlayer_norm)
        utterance_video = torch.cat((final_h1v, final_h2v), dim=2).permute(1, 0, 2).contiguous().view(batch_size, -1)

        # extract features from acoustic modality
        final_h1a, final_h2a = self.extract_features(acoustic, lengths, self.arnn1, self.arnn2, self.alayer_norm)
        utterance_audio = torch.cat((final_h1a, final_h2a), dim=2).permute(1, 0, 2).contiguous().view(batch_size, -1)

        # Shared-private encoders
        self.shared_modaties(utterance_text, utterance_video, utterance_audio)
        
         # --------------------------------------------------------------------------------------------
        # 将128 * 128--》torch.Size([128, 1, 128])
        # batachsize--特征
        # print(self.utt_shared_v.shape)
        # torch.Size([128, 128])
        # utt_shared_v = self.utt_shared_v.unsqueeze(1)
        # torch.Size([128, 1, 128])   utt_shared_v和self.utt_shared_v不是一个东西 后者不变
        # utt_shared_t = self.utt_shared_t.unsqueeze(1)
        # utt_shared_a = self.utt_shared_a.unsqueeze(1)

        # utt_shared_a2 = self.utt_shared_a2.unsqueeze(1)
        # utt_shared_t2 = self.utt_shared_t2.unsqueeze(1)
        # utt_shared_v2 = self.utt_shared_v2.unsqueeze(1)
        # # # print(self.utt_shared_a2.shape)
        
        # self.batchnorm1(self.utt_shared_a2)
        # self.batchnorm1(self.utt_shared_t2)
        # self.batchnorm1(self.utt_shared_v2)
        # self.batchnorm1(self.utt_shared_a)
        # self.batchnorm1(self.utt_shared_t)
        # self.batchnorm1(self.utt_shared_v)

        # fused_t_v_P, fused_v_t_P , fused_a_t_P  = self.multiattn(utt_shared_t, utt_shared_v,  utt_shared_a)

        # fused_t_a_I, fused_a_t_I , fused_v_t_I = self.multiattn(utt_shared_t2, utt_shared_a2, utt_shared_v2)

        # # # # 将torch.Size([128, 1, 128])--》128 * 128
        # # # # batachsize--特征
        # fused_audio_features1 = fused_a_t_P.squeeze(1)
        # fused_text_features1 = fused_t_v_P.squeeze(1)
        # fused_visual_features1 = fused_v_t_P.squeeze(1)

        # fused_visual_features2 = fused_v_t_I.squeeze(1)
        # fused_text_features2 = fused_t_a_I.squeeze(1)
        # fused_audio_features2 = fused_a_t_I.squeeze(1)

        # # #  h3.shape == torch.Size([2, 128, 128])
        # # # 还是以前一样2个模态表示极性和强度
        # h3 = torch.stack((fused_text_features1,fused_visual_features1),dim=0)
        # h4 = torch.stack((fused_text_features2,fused_audio_features2),dim=0)

        # ------------------------------------------------------------------------------------------------

    
        h1 = torch.stack((self.utt_shared_v, self.utt_shared_t,self.utt_shared_a), dim=0)
        h2 = torch.stack((self.utt_shared_a2, self.utt_shared_t2,self.utt_shared_v2), dim=0)
        
        # 不使用C-MLP
        # h1_MLP = self.batchnorm(h1.permute(1, 0, 2))
        # h2_MLP = self.batchnorm(h2.permute(1, 0, 2))
        # print(h1_MLP.shape) torch.Size([128, 3, 128])
        
        # 使用C-MLP
        h1 = self.batchnorm(h1.permute(1, 0, 2))
        h2 = self.batchnorm(h2.permute(1, 0, 2))
        # print(h1.shape) torch.Size([128, 3, 128])

        h1 = self.MLP_Communicator1(h1).permute(1,0,2)
        h2 = self.MLP_Communicator2(h2).permute(1,0,2)
        # print(h1.shape) torch.Size([3, 128, 128])

        
        # --------------------MLP-ATTN------------------------------------------------
        # # 使用C-MLP
        # torch.Size([3, 128, 128])->torch.Size([1, 128, 128])
        sum_reduced_h1 = torch.sum(h1, dim=0, keepdim=True)
        sum_reduced_h2 = torch.sum(h2, dim=0, keepdim=True)
        
        # 不使用C-MLP 要先将torch.Size([128, 2, 128])-》torch.Size([2, 128, 128])->torch.Size([1, 128, 128])
        # sum_reduced_h1 = torch.sum(h1_MLP.permute(1,0,2), dim=0, keepdim=True)
        # sum_reduced_h2 = torch.sum(h2_MLP.permute(1,0,2), dim=0, keepdim=True)
        
        # torch.Size([1, 128, 128])-》torch.Size([128, 1, 128])
        sum_reduced_h1 = sum_reduced_h1.permute(1, 0, 2)
        sum_reduced_h2 = sum_reduced_h2.permute(1, 0, 2)
        
         # 将128 * 128--》torch.Size([128, 1, 128])        
         # # torch.Size([128, 1, 128])   utt_shared_v和self.utt_shared_v不是一个东西 后者不变
        utt_shared_v = self.utt_shared_v.unsqueeze(1)
        utt_shared_t = self.utt_shared_t.unsqueeze(1)
        utt_shared_a = self.utt_shared_a.unsqueeze(1)

        utt_shared_a2 = self.utt_shared_a2.unsqueeze(1)
        utt_shared_t2 = self.utt_shared_t2.unsqueeze(1)
        utt_shared_v2 = self.utt_shared_v2.unsqueeze(1)

        fused_t_v_a_P = self.mlp_attn(sum_reduced_h1, utt_shared_v,  utt_shared_t, utt_shared_a)
        fused_t_a_v_I= self.mlp_attn(sum_reduced_h2, utt_shared_a2, utt_shared_t2, utt_shared_v2)
        # print(fused_t_a_I.shape) torch.Size([128, 1, 128])

        #  将torch.Size([128, 1, 128])--》128 * 128
        fused_text_features1 = fused_t_v_a_P.squeeze(1)

        fused_text_features2 = fused_t_a_v_I.squeeze(1)

        # ---------------------------------使用原先的混合方式容融合-------------------------------------------

        # print(h1.shape) torch.Size([2, 128, 128])
        # h1 = torch.cat((h1[0], h1[1]), dim=1)
        # h2 = torch.cat((h2[0], h2[1]), dim=1)
        # # print(h1.shape) torch.Size([128, 256])


        # # 下面2行用MLP-ATTN
        # h1 = fused_text_features1
        # h2 = fused_text_features2
        # norm1 = torch.norm(h1, dim = 1,p=1)
        # norm2 = torch.norm(h2, dim = 1,p=1)
        # # print(norm1.shape) torch.Size([128])
        # self.scale = norm2
        # self.polar_vector = h1
        
        
        # 设置极性向量
        self.polar_vector = fused_text_features1
        
        # 使用可学习的神经网络预测情感极性
        polar_logits = self.polar_classifier(self.polar_vector)  # [batch_size, 2]
        
        # 添加温度系数使概率分布更加平滑或尖锐
        temperature = 0.5  # 小于1使分布更尖锐，大于1使分布更平滑
        polar_probs = torch.softmax(polar_logits / temperature, dim=1)  # [batch_size, 2]
        
        # 存储概率分布用于软标签
        self.polar_vector_probs = polar_probs  # 类别概率
        self.polar_labels = torch.argmax(polar_probs, dim=1)  
        
        self.scale = torch.norm(fused_text_features2, dim = 1, p=1)
        
        # print("polar_vector_size",self.scale.shape,self.scale)
        # # 这个就是F
        # h1 = h1 * (torch.div(norm2.unsqueeze(1), norm1.unsqueeze(1)))
        # print(h1.shape)torch.Size([128, 256])
        
        # -------------------------------使用MATNN----------------------------------------------------------
        # hm = h1.unsqueeze(1)
        # hn = h2.unsqueeze(1)
        # torch.Size([128, 1, 256])
        
        hm = fused_text_features1.unsqueeze(1)
        hn = fused_text_features2.unsqueeze(1)
        # print(hn.shape) torch.Size([128, 1, 128])
        
        hw,hM,h__ = self.multiattn(hm,hn,hm)
        # print(hw.shape)
        # torch.Size([128, 1, 256])
        # print(hw.shape)
        h1 = hw.squeeze(1)
        h2 = hM.squeeze(1)
        h1 = torch.stack((h1, h2), dim=0)
        # torch.Size([128, 256])
        h1 = torch.cat((h1[0], h1[1]), dim=1)
        # ------------------------------------------------------------------------------------

        o7 = self.fusion1(h1)

        o8 = self.fusion(o7)
        # print(o7.shape) #torch.Size([128, 1])
        return o7,o8

    def shared_modaties(self, utterance_t, utterance_v, utterance_a):

        # Projecting to same sized space
        self.utt_t_orig = utterance_t = self.project_t(utterance_t)
        self.utt_v_orig = utterance_v = self.project_v(utterance_v)
        self.utt_a_orig = utterance_a = self.project_a(utterance_a)

        self.utt_shared_t = self.shared1(utterance_t)
        self.utt_shared_v = self.shared1(utterance_v)
        # 自己添加
        self.utt_shared_a = self.shared1(utterance_a)
        
        self.utt_shared_t2 = self.shared2(utterance_t)
        self.utt_shared_a2 = self.shared2(utterance_a)
        # 自己添加
        self.utt_shared_v2 = self.shared2(utterance_v)
    def forward(self, video, acoustic, lengths, bert_sent, bert_sent_type, bert_sent_mask):
        o0,o1 = self.alignment(video, acoustic, lengths, bert_sent, bert_sent_type, bert_sent_mask)
        # print(o.shape)-->torch.Size([128, 1])
        return o0,o1

class MLP_block(nn.Module):
    def __init__(self, input_size, hidden_size, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, input_size),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = self.net(x)
        return x

# 跨模态MLP
class MLP_Communicator(nn.Module):
    def __init__(self, token, channel, hidden_size, depth=1):
        super(MLP_Communicator, self).__init__()
        self.depth = depth
        self.token_mixer = nn.Sequential(
            Rearrange('b n d -> b d n'),
            MLP_block(input_size=channel, hidden_size=hidden_size),
            Rearrange('b n d -> b d n')
        )
        self.channel_mixer = nn.Sequential(
            MLP_block(input_size=token, hidden_size=hidden_size)
        )

    def forward(self, x):
        for _ in range(self.depth):
            x = x + self.token_mixer(x)
            x = x + self.channel_mixer(x)
        return x
        # 在 forward 方法的最后
        return fc_outputs, output, polar_logits  # 添加极性预测结果
