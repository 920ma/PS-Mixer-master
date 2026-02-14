import argparse
from datetime import datetime
from pathlib import Path
import pprint
from torch import optim
import torch.nn as nn

from config_old import project_dir

# path to a pretrained word embedding file
word_emb_path = r"C:\Users\HP\Documents\myz\CMU-MultimodalSDK\glove.840B.300d\glove.840B.300d.txt"
assert(word_emb_path is not None)

sdk_dir = Path(r"C:\Users\HP\Documents\myz\CMU-MultimodalSDK")
data_dir = Path(r"C:\Users\HP\Documents\myz\CMU-MultimodalSDK\datasets")
data_dict = {'mosi': data_dir.joinpath('MOSI'), 'mosei': data_dir.joinpath(
    'MOSEI'), 'ur_funny': data_dir.joinpath('UR_FUNNY'), 'iemocap': data_dir.joinpath('IEMOCAP')}
optimizer_dict = {'RMSprop': optim.RMSprop, 'Adam': optim.Adam}
activation_dict = {'elu': nn.ELU, "hardshrink": nn.Hardshrink, "hardtanh": nn.Hardtanh,
                   "leakyrelu": nn.LeakyReLU, "prelu": nn.PReLU, "relu": nn.ReLU, "rrelu": nn.RReLU,
                   "tanh": nn.Tanh,"gelu":nn.GELU}


def str2bool(v):
    """string to boolean"""
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


class Config(object):
    def __init__(self, **kwargs):
        """Configuration Class: set kwargs as class attributes with setattr"""
        if kwargs is not None:
            for key, value in kwargs.items():
                if key == 'optimizer':
                    value = optimizer_dict[value]
                if key == 'activation':
                    value = activation_dict[value]
                setattr(self, key, value)


        self.dataset_dir = data_dict[self.data.lower()]
        self.sdk_dir = sdk_dir
        # Glove path
        self.word_emb_path = word_emb_path

        self.data_dir = self.dataset_dir

    def __str__(self):
        """Pretty-print configurations in alphabetical order"""
        config_str = 'Configurations\n'
        config_str += pprint.pformat(self.__dict__)
        return config_str


def get_config(parse=True, **optional_kwargs):
    """
    Get configurations as attributes of class
    1. Parse configurations with argparse.
    2. Create Config class initilized with parsed kwargs.
    3. Return Config class.
    """
    parser = argparse.ArgumentParser()

    # Mode
    parser.add_argument('--mode', type=str, default='train')

    #Bert
    parser.add_argument('--use_bert', type=str2bool, default=True)
    parser.add_argument('--use_cmd_sim', type=str2bool, default=True)

    # Train
    time_now = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    parser.add_argument('--name', type=str, default=f"{time_now}")  # saved-model's name
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--n_epoch', type=int, default=50)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--trials', type=int, default=3)

    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--optimizer', type=str, default='Adam')

    parser.add_argument('--rnncell', type=str, default='lstm')  # lstm or GRU
    parser.add_argument('--embedding_size', type=int, default=300)  # embedding size in bert
    parser.add_argument('--hidden_size', type=int, default=128)  # modality embedding size
    parser.add_argument('--mlp_hidden_size', type=int, default=64)  # mlp-communicator hidden size
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--depth', type=int, default=1)  # mlp-communicator depth number

    # Selectin activation from 'elu', "hardshrink", "hardtanh", "leakyrelu", "prelu", "relu", "rrelu", "tanh"
    parser.add_argument('--activation', type=str, default='relu')
    
# c
#
    # three loss weights
    parser.add_argument('--cls_weight', type=float, default=1)
    parser.add_argument('--polar_weight', type=float, default=0.25) 
    parser.add_argument('--scale_weight', type=float, default=0.1)
    parser.add_argument('--SWLC_weight', type=float, default=0.9)

    # 新增：作用于PV和IV的SWLC损失权重
    parser.add_argument('--swlc_pv_weight', type=float, default=0.0, help='Weight for SWLC loss on polarity vector')
    parser.add_argument('--swlc_iv_weight', type=float, default=0.0, help='Weight for SWLC loss on intensity vector')
    parser.add_argument('--SWLC_binary_weight', type=float, default=0.5, help='Weight for SWLC binary loss')


    parser.add_argument('--model', type=str,
                        default='PS_Mixer', help='one of {PS_Mixer, }')

    parser.add_argument('--test_duration', type=int, default=1)
    parser.add_argument('--dedicated-scheduler', action='store_true', default=False, 
                   help='Use first GPU as dedicated scheduler')

    # Add GPU ID argument
    parser.add_argument('--gpu', type=str, default='-1', help='GPU ID to use. -1 for CPU or automatic selection.')

    # Data
    # parser.add_argument('--data', type=str, default='mosi')  # mosi or mosei
    parser.add_argument('--data', type=str, default='mosei')
    # Parse arguments
    if parse:
        kwargs = parser.parse_args()
    else:
        kwargs = parser.parse_known_args()[0]

    print(kwargs.data)
    
    # def extract_parts(s):
    #     parts = s.split('_')
    #     number_part = float(parts[0])
    #     string_part = parts[1]
    #     return number_part, string_part
    # input_string = kwargs.data
    # number, kwargs.data = extract_parts(input_string)
    
    if kwargs.data == "mosi":
        # kwargs.scale_weight = number
        kwargs.num_classes = 1
        # kwargs.batch_size = 128 ##default
        kwargs.batch_size = 128
        kwargs.depth = 1
    elif kwargs.data == "mosei":
        kwargs.num_classes = 1
        # kwargs.batch_size = 64 ##default
        kwargs.batch_size = 32
        kwargs.depth = 1
    elif kwargs.data == "iemocap":
        kwargs.num_classes = 1
        # kwargs.batch_size = 64 ##default
        kwargs.batch_size = 16
        kwargs.depth = 1
    elif kwargs.data == "ur_funny":
        kwargs.num_classes = 2
        kwargs.batch_size = 32
    else:
        print("No dataset mentioned")
        exit()

    # Namespace => Dictionary
    kwargs = vars(kwargs)
    kwargs.update(optional_kwargs)

    return Config(**kwargs)