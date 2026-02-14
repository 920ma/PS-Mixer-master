import sys
import os
import re
import pickle
import numpy as np
from tqdm import tqdm
from collections import defaultdict
import torch
import h5py
from torch.nn.utils.rnn import pad_sequence
import random
import torch.utils.data as data
from PIL import Image
import torchvision.transforms as transforms
from abc import ABCMeta, abstractmethod

try:
    from mmsdk import mmdatasdk as md
except:
    print("please install mmsdk first(https://github.com/A2Zadeh/CMU-MultimodalSDK)")
from subprocess import check_call



"""
The method of data process is used in MISA, thanks to:
@article{hazarika2020misa,
  title={MISA: Modality-Invariant and-Specific Representations for Multimodal Sentiment Analysis},
  author={Hazarika, Devamanyu and Zimmermann, Roger and Poria, Soujanya},
  journal={arXiv preprint arXiv:2005.03545},
  year={2020}
}
"""
def to_pickle(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


# construct a word2id mapping that automatically takes increment when new words are encountered
word2id = defaultdict(lambda: len(word2id))
UNK = word2id['<unk>']
PAD = word2id['<pad>']


# turn off the word2id - define a named function here to allow for pickling
def return_unk():
    return UNK


#  transfer word into glove embedding
def load_emb(w2i, path_to_embedding, embedding_size=300, embedding_vocab=2196017, init_emb=None):
    if init_emb is None:
        emb_mat = np.random.randn(len(w2i), embedding_size)
    else:
        emb_mat = init_emb
    f = open(path_to_embedding, 'r')
    found = 0
    for line in tqdm(f, total=embedding_vocab):
        content = line.strip().split()
        vector = np.asarray(list(map(lambda x: float(x), content[-300:])))
        word = ' '.join(content[:-300])
        if word in w2i:
            idx = w2i[word]
            emb_mat[idx, :] = vector
            found += 1
    print(f"Found {found} words in the embedding file.")
    return torch.tensor(emb_mat).float()


class MOSI:
    def __init__(self, config):
        if config.sdk_dir is None:
            print("SDK path is not specified! Please specify first in config.py")
            exit(0)
        else:
            sys.path.append(str(config.sdk_dir))

        DATA_PATH = str(config.dataset_dir)
        CACHE_PATH = DATA_PATH + '/embedding_and_mapping.pt'

        # If cached data if already exists
        try:
            self.train = load_pickle(DATA_PATH + '/train.pkl')
            self.dev = load_pickle(DATA_PATH + '/dev.pkl')
            self.test = load_pickle(DATA_PATH + '/test.pkl')
            self.pretrained_emb, self.word2id = torch.load(CACHE_PATH)
        except:
            # create folders for storing the data
            if not os.path.exists(DATA_PATH):
                check_call(' '.join(['mkdir', '-p', DATA_PATH]), shell=True)

            # download highlevel features, low-level (raw) data and labels for the dataset MOSI
            # if the files are already present, instead of downloading it you just load it yourself.
            # here we use CMU_MOSI dataset as example.
            DATASET = md.cmu_mosi
            try:
                md.mmdataset(DATASET.highlevel, DATA_PATH)
            except RuntimeError:
                print("High-level features have been downloaded previously.")

            try:
                md.mmdataset(DATASET.raw, DATA_PATH)
            except RuntimeError:
                print("Raw data have been downloaded previously.")

            try:
                md.mmdataset(DATASET.labels, DATA_PATH)
            except RuntimeError:
                print("Labels have been downloaded previously.")

            # define your different modalities - refer to the filenames of the CSD files
            visual_field = 'CMU_MOSI_VisualFacet_4.1'
            acoustic_field = 'CMU_MOSI_COVAREP'
            text_field = 'CMU_MOSI_TimestampedWords'

            features = [
                text_field,
                visual_field,
                acoustic_field
            ]

            recipe = {feat: os.path.join(DATA_PATH, feat) + '.csd' for feat in features}
            dataset = md.mmdataset(recipe)

            # we define a simple averaging function that does not depend on intervals
            def avg(intervals: np.array, features: np.array) -> np.array:
                try:
                    return np.average(features, axis=0)
                except:
                    return features

            # first we align to words with averaging, collapse_function receives a list of functions
            dataset.align(text_field, collapse_functions=[avg])

            label_field = 'CMU_MOSI_Opinion_Labels'

            # we add and align to lables to obtain labeled segments
            # this time we don't apply collapse functions so that the temporal sequences are preserved
            label_recipe = {label_field: os.path.join(DATA_PATH, label_field + '.csd')}
            dataset.add_computational_sequences(label_recipe, destination=None)
            dataset.align(label_field)

            # obtain the train/dev/test splits - these splits are based on video IDs
            train_split = DATASET.standard_folds.standard_train_fold
            dev_split = DATASET.standard_folds.standard_valid_fold
            test_split = DATASET.standard_folds.standard_test_fold

            # a sentinel epsilon for safe division, without it we will replace illegal values with a constant
            EPS = 1e-6

            # place holders for the final train/dev/test dataset
            self.train = train = []
            self.dev = dev = []
            self.test = test = []
            self.word2id = word2id

            # define a regular expression to extract the video ID out of the keys
            pattern = re.compile('(.*)\[.*\]')
            num_drop = 0  # a counter to count how many data points went into some processing issues

            for segment in dataset[label_field].keys():

                # get the video ID and the features out of the aligned dataset
                vid = re.search(pattern, segment).group(1)
                label = dataset[label_field][segment]['features']
                _words = dataset[text_field][segment]['features']
                _visual = dataset[visual_field][segment]['features']
                _acoustic = dataset[acoustic_field][segment]['features']

                # if the sequences are not same length after alignment, there must be some problem with some modalities
                # we should drop it or inspect the data again
                if not _words.shape[0] == _visual.shape[0] == _acoustic.shape[0]:
                    print(
                        f"Encountered datapoint {vid} with text shape {_words.shape}, visual shape {_visual.shape}, acoustic shape {_acoustic.shape}")
                    num_drop += 1
                    continue

                # remove nan values
                label = np.nan_to_num(label)
                _visual = np.nan_to_num(_visual)
                _acoustic = np.nan_to_num(_acoustic)

                # remove speech pause tokens - this is in general helpful
                # we should remove speech pauses and corresponding visual/acoustic features together
                # otherwise modalities would no longer be aligned
                actual_words = []
                words = []
                visual = []
                acoustic = []
                for i, word in enumerate(_words):
                    if word[0] != b'sp':
                        actual_words.append(word[0].decode('utf-8'))
                        words.append(
                            word2id[word[0].decode('utf-8')])  # SDK stores strings as bytes, decode into strings here
                        visual.append(_visual[i, :])
                        acoustic.append(_acoustic[i, :])

                words = np.asarray(words)
                visual = np.asarray(visual)
                acoustic = np.asarray(acoustic)

                # z-normalization per instance and remove nan/infs
                visual = np.nan_to_num(
                    (visual - visual.mean(0, keepdims=True)) / (EPS + np.std(visual, axis=0, keepdims=True)))
                acoustic = np.nan_to_num(
                    (acoustic - acoustic.mean(0, keepdims=True)) / (EPS + np.std(acoustic, axis=0, keepdims=True)))

                if vid in train_split:
                    train.append(((words, visual, acoustic, actual_words), label, segment))
                elif vid in dev_split:
                    dev.append(((words, visual, acoustic, actual_words), label, segment))
                elif vid in test_split:
                    test.append(((words, visual, acoustic, actual_words), label, segment))
                else:
                    print(f"Found video that doesn't belong to any splits: {vid}")

            print(f"Total number of {num_drop} datapoints have been dropped.")

            word2id.default_factory = return_unk

            # Save glove embeddings cache too
            self.pretrained_emb = pretrained_emb = load_emb(word2id, config.word_emb_path)
            torch.save((pretrained_emb, word2id), CACHE_PATH)

            # Save pickles
            to_pickle(train, DATA_PATH + '/train.pkl')
            to_pickle(dev, DATA_PATH + '/dev.pkl')
            to_pickle(test, DATA_PATH + '/test.pkl')

    def get_data(self, mode):

        if mode == "train":
            return self.train, self.word2id, self.pretrained_emb
        elif mode == "dev":
            return self.dev, self.word2id, self.pretrained_emb
        elif mode == "test":
            return self.test, self.word2id, self.pretrained_emb
        else:
            print("Mode is not set properly (train/dev/test)")
            exit()


class MOSEI:
    def __init__(self, config):

        if config.sdk_dir is None:
            print("SDK path is not specified! Please specify first in config.py")
            exit(0)
        else:
            sys.path.append(str(config.sdk_dir))

        DATA_PATH = str(config.dataset_dir)
        CACHE_PATH = DATA_PATH + '/embedding_and_mapping.pt'

        # If cached data if already exists
        try:
            self.train = load_pickle(DATA_PATH + '/train.pkl')
            self.dev = load_pickle(DATA_PATH + '/dev.pkl')
            self.test = load_pickle(DATA_PATH + '/test.pkl')
            self.pretrained_emb, self.word2id = torch.load(CACHE_PATH)
        except:
            # create folders for storing the data
            if not os.path.exists(DATA_PATH):
                check_call(' '.join(['mkdir', '-p', DATA_PATH]), shell=True)

            # download highlevel features, low-level (raw) data and labels for the dataset MOSEI
            # if the files are already present, instead of downloading it you just load it yourself.
            DATASET = md.cmu_mosei
            try:
                md.mmdataset(DATASET.highlevel, DATA_PATH)
            except RuntimeError:
                print("High-level features have been downloaded previously.")

            try:
                md.mmdataset(DATASET.raw, DATA_PATH)
            except RuntimeError:
                print("Raw data have been downloaded previously.")

            try:
                md.mmdataset(DATASET.labels, DATA_PATH)
            except RuntimeError:
                print("Labels have been downloaded previously.")

            # define your different modalities - refer to the filenames of the CSD files
            visual_field = 'CMU_MOSEI_VisualFacet42'
            acoustic_field = 'CMU_MOSEI_COVAREP'
            text_field = 'CMU_MOSEI_TimestampedWords'

            features = [
                text_field,
                visual_field,
                acoustic_field
            ]

            recipe = {feat: os.path.join(DATA_PATH, feat) + '.csd' for feat in features}
            print(recipe)
            dataset = md.mmdataset(recipe)

            # we define a simple averaging function that does not depend on intervals
            def avg(intervals: np.array, features: np.array) -> np.array:
                try:
                    return np.average(features, axis=0)
                except:
                    return features

            # first we align to words with averaging, collapse_function receives a list of functions
            dataset.align(text_field, collapse_functions=[avg])

            label_field = 'CMU_MOSEI_LabelsSentiment'

            # we add and align to lables to obtain labeled segments
            # this time we don't apply collapse functions so that the temporal sequences are preserved
            label_recipe = {label_field: os.path.join(DATA_PATH, label_field + '.csd')}
            dataset.add_computational_sequences(label_recipe, destination=None)
            dataset.align(label_field)

            # obtain the train/dev/test splits - these splits are based on video IDs
            train_split = DATASET.standard_folds.standard_train_fold
            dev_split = DATASET.standard_folds.standard_valid_fold
            test_split = DATASET.standard_folds.standard_test_fold

            # a sentinel epsilon for safe division, without it we will replace illegal values with a constant
            EPS = 1e-6

            # place holders for the final train/dev/test dataset
            self.train = train = []
            self.dev = dev = []
            self.test = test = []
            self.word2id = word2id

            # define a regular expression to extract the video ID out of the keys
            pattern = re.compile('(.*)\[.*\]')
            num_drop = 0  # a counter to count how many data points went into some processing issues

            for segment in dataset[label_field].keys():

                # get the video ID and the features out of the aligned dataset
                try:
                    vid = re.search(pattern, segment).group(1)
                    label = dataset[label_field][segment]['features']
                    _words = dataset[text_field][segment]['features']
                    _visual = dataset[visual_field][segment]['features']
                    _acoustic = dataset[acoustic_field][segment]['features']
                except:
                    continue

                # if the sequences are not same length after alignment, there must be some problem with some modalities
                # we should drop it or inspect the data again
                if not _words.shape[0] == _visual.shape[0] == _acoustic.shape[0]:
                    print(
                        f"Encountered datapoint {vid} with text shape {_words.shape}, visual shape {_visual.shape}, acoustic shape {_acoustic.shape}")
                    num_drop += 1
                    continue

                # remove nan values
                label = np.nan_to_num(label)
                _visual = np.nan_to_num(_visual)
                _acoustic = np.nan_to_num(_acoustic)

                # remove speech pause tokens - this is in general helpful
                # we should remove speech pauses and corresponding visual/acoustic features together
                # otherwise modalities would no longer be aligned
                actual_words = []
                words = []
                visual = []
                acoustic = []
                for i, word in enumerate(_words):
                    if word[0] != b'sp':
                        actual_words.append(word[0].decode('utf-8'))
                        words.append(
                            word2id[word[0].decode('utf-8')])  # SDK stores strings as bytes, decode into strings here
                        visual.append(_visual[i, :])
                        acoustic.append(_acoustic[i, :])

                words = np.asarray(words)
                visual = np.asarray(visual)
                acoustic = np.asarray(acoustic)

                # z-normalization per instance and remove nan/infs
                visual = np.nan_to_num(
                    (visual - visual.mean(0, keepdims=True)) / (EPS + np.std(visual, axis=0, keepdims=True)))
                acoustic = np.nan_to_num(
                    (acoustic - acoustic.mean(0, keepdims=True)) / (EPS + np.std(acoustic, axis=0, keepdims=True)))

                if vid in train_split:
                    train.append(((words, visual, acoustic, actual_words), label, segment))

                elif vid in dev_split:
                    dev.append(((words, visual, acoustic, actual_words), label, segment))
                elif vid in test_split:
                    test.append(((words, visual, acoustic, actual_words), label, segment))
                else:
                    print(f"Found video that doesn't belong to any splits: {vid}")

            print(f"Total number of {num_drop} datapoints have been dropped.")

            word2id.default_factory = return_unk

            # Save glove embeddings cache too
            self.pretrained_emb = pretrained_emb = load_emb(word2id, config.word_emb_path)
            torch.save((pretrained_emb, word2id), CACHE_PATH)

            # Save pickles
            to_pickle(train, DATA_PATH + '/train.pkl')
            to_pickle(dev, DATA_PATH + '/dev.pkl')
            to_pickle(test, DATA_PATH + '/test.pkl')

    def get_data(self, mode):

        if mode == "train":
            return self.train, self.word2id, self.pretrained_emb
        elif mode == "dev":
            return self.dev, self.word2id, self.pretrained_emb
        elif mode == "test":
            return self.test, self.word2id, self.pretrained_emb
        else:
            print("Mode is not set properly (train/dev/test)")
            exit()

class UR_FUNNY:
    def __init__(self, config):

        
        DATA_PATH = str(config.dataset_dir)
        CACHE_PATH = DATA_PATH + '/embedding_and_mapping.pt'

        # If cached data if already exists
        try:
            self.train = load_pickle(DATA_PATH + '/train.pkl')
            self.dev = load_pickle(DATA_PATH + '/dev.pkl')
            self.test = load_pickle(DATA_PATH + '/test.pkl')
            self.pretrained_emb, self.word2id = torch.load(CACHE_PATH)

        except:


            # create folders for storing the data
            if not os.path.exists(DATA_PATH):
                check_call(' '.join(['mkdir', '-p', DATA_PATH]), shell=True)


            data_folds=load_pickle(DATA_PATH + '/data_folds.pkl')
            train_split=data_folds['train']
            dev_split=data_folds['dev']
            test_split=data_folds['test']

            

            word_aligned_openface_sdk=load_pickle(DATA_PATH + "/openface_features_sdk.pkl")
            word_aligned_covarep_sdk=load_pickle(DATA_PATH + "/covarep_features_sdk.pkl")
            word_embedding_idx_sdk=load_pickle(DATA_PATH + "/word_embedding_indexes_sdk.pkl")
            # word_list_sdk=load_pickle(DATA_PATH + "/word_list.pkl")
            word_list_sdk=load_pickle(DATA_PATH + "/word_embedding_list.pkl")
            humor_label_sdk = load_pickle(DATA_PATH + "/humor_label_sdk.pkl")

            # a sentinel epsilon for safe division, without it we will replace illegal values with a constant
            EPS = 1e-6

            # place holders for the final train/dev/test dataset
            self.train = train = []
            self.dev = dev = []
            self.test = test = []
            self.word2id = word2id

            num_drop = 0 # a counter to count how many data points went into some processing issues

            # Iterate over all possible utterances
            for key in humor_label_sdk.keys():

                label = np.array(humor_label_sdk[key], dtype=int)
                _word_id = np.array(word_embedding_idx_sdk[key]['punchline_embedding_indexes'])
                _acoustic = np.array(word_aligned_covarep_sdk[key]['punchline_features'])
                _visual = np.array(word_aligned_openface_sdk[key]['punchline_features'])


                if not _word_id.shape[0] == _acoustic.shape[0] == _visual.shape[0]:
                    num_drop += 1
                    continue

                # remove nan values
                label = np.array([np.nan_to_num(label)])[:, np.newaxis]
                _visual = np.nan_to_num(_visual)
                _acoustic = np.nan_to_num(_acoustic)


                actual_words = []
                words = []
                visual = []
                acoustic = []
                # for i, word_id in enumerate(_word_id):
                #     word = word_list_sdk[word_id]
                #     actual_words.append(word)
                #     words.append(word2id[word])
                #     visual.append(_visual[i, :])
                #     acoustic.append(_acoustic[i, :])
                for i, word_id in enumerate(_word_id):
                    # 移除调试打印语句，避免大量输出
                    # print("word_id: ", word_id)
                    
                    # 确保word_id是可哈希类型
                    if isinstance(word_id, np.ndarray):
                        # 如果是数组，转换为标量
                        word_id = word_id.item() if word_id.size == 1 else int(word_id[0])
                    
                    try:
                        word = word_list_sdk[word_id]
                        actual_words.append(word)
                        
                        # 确保word是可哈希类型
                        if isinstance(word, np.ndarray):
                            word = str(word)
                            
                        words.append(word2id[word])
                        visual.append(_visual[i, :])
                        acoustic.append(_acoustic[i, :])
                    except (TypeError, IndexError, KeyError) as e:
                        print(f"处理word_id时出错: {word_id}, 错误: {e}")
                        # 使用默认值或跳过此项
                        actual_words.append("<unk>")
                        words.append(UNK)  # 使用未知词的ID
                        visual.append(_visual[i, :])
                        acoustic.append(_acoustic[i, :])

                words = np.asarray(words)
                visual = np.asarray(visual)
                acoustic = np.asarray(acoustic)

                # z-normalization per instance and remove nan/infs
                visual = np.nan_to_num((visual - visual.mean(0, keepdims=True)) / (EPS + np.std(visual, axis=0, keepdims=True)))
                acoustic = np.nan_to_num((acoustic - acoustic.mean(0, keepdims=True)) / (EPS + np.std(acoustic, axis=0, keepdims=True)))

                if key in train_split:
                    train.append(((words, visual, acoustic, actual_words), label))
                elif key in dev_split:
                    dev.append(((words, visual, acoustic, actual_words), label))
                elif key in test_split:
                    test.append(((words, visual, acoustic, actual_words), label))
                else:
                    print(f"Found video that doesn't belong to any splits: {key}")

            print(f"Total number of {num_drop} datapoints have been dropped.")
            word2id.default_factory = return_unk

            # Save glove embeddings cache too
            self.pretrained_emb = pretrained_emb = load_emb(word2id, config.word_emb_path)
            torch.save((pretrained_emb, word2id), CACHE_PATH)

            # Save pickles
            to_pickle(train, DATA_PATH + '/train.pkl')
            to_pickle(dev, DATA_PATH + '/dev.pkl')
            to_pickle(test, DATA_PATH + '/test.pkl')

    def get_data(self, mode):

        if mode == "train":
            return self.train, self.word2id, self.pretrained_emb
        elif mode == "dev":
            return self.dev, self.word2id, self.pretrained_emb
        elif mode == "test":
            return self.test, self.word2id, self.pretrained_emb
        else:
            print("Mode is not set properly (train/dev/test)")
            exit()
# 添加IEMOCAP数据集类
class opt:
    """
    用于存储各种配置选项和参数
    Class opt

    Attributes:
        A_type (str): Type of audio feature extraction method. Default is "comparE".
        V_type (str): Type of visual feature extraction method. Default is "denseface".
        L_type (str): Type of language feature extraction method. Default is "bert_large".
        norm_method (str): Normalization method to be used. Default is "trn".
        corpus_name (str): Name of the corpus being used. Default is "IEMOCAP".
        in_mem (bool): Flag indicating whether to load data into memory. Default is False.
        cvNo (int): Cross-validation fold number. Default is 1.
    """
    A_type = "comparE"
    V_type = "denseface"
    L_type = "bert_large"
    norm_method = "trn"
    corpus_name = "IEMOCAP"
    in_mem = False
    cvNo = 1

class ABC(metaclass=ABCMeta):
    """Helper class that provides a standard way to create an ABC using
    inheritance.
    """
    __slots__ = ()

class BaseDataset(data.Dataset, ABC):
    """
    iemocap数据集加载
    iemocap数据集未使用
    This class is an abstract base class (ABC) for datasets.

    To create a subclass, you need to implement the following four functions:
    -- <__init__>:                      initialize the class, first call BaseDataset.__init__(self, opt).
    -- <__len__>:                       return the size of dataset.
    -- <__getitem__>:                   get a data point.
    -- <modify_commandline_options>:    (optionally) add dataset-specific options and set default options.
    """

    def __init__(self, opt):
        """Initialize the class; save the options in the class

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        self.opt = opt
        self.manual_collate_fn = False
        # self.root = opt.dataroot

    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add new dataset-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.
        """
        return parser

    @abstractmethod
    def __len__(self):
        """Return the total number of images in the dataset."""
        return 0

    @abstractmethod
    def __getitem__(self, index):
        """Return a data point and its metadata information.

        Parameters:
            index - - a random integer for data indexing

        Returns:
            a dictionary of data with their names. It ususally contains the data itself and its metadata information.
        """
        pass


def get_params(opt, size):
    w, h = size
    new_h = h
    new_w = w
    if opt.preprocess == "resize_and_crop":
        new_h = new_w = opt.load_size
    elif opt.preprocess == "scale_width_and_crop":
        new_w = opt.load_size
        new_h = opt.load_size * h // w

    x = random.randint(0, np.maximum(0, new_w - opt.crop_size))
    y = random.randint(0, np.maximum(0, new_h - opt.crop_size))

    flip = random.random() > 0.5

    return {"crop_pos": (x, y), "flip": flip}


def get_transform(
    opt, params=None, grayscale=False, method=Image.BICUBIC, convert=True
):
    transform_list = []
    if grayscale:
        transform_list.append(transforms.Grayscale(1))
    if "resize" in opt.preprocess:
        osize = [opt.load_size, opt.load_size]
        transform_list.append(transforms.Resize(osize, method))
    elif "scale_width" in opt.preprocess:
        transform_list.append(
            transforms.Lambda(lambda img: __scale_width(img, opt.load_size, method))
        )

    if "crop" in opt.preprocess:
        if params is None:
            transform_list.append(transforms.RandomCrop(opt.crop_size))
        else:
            transform_list.append(
                transforms.Lambda(
                    lambda img: __crop(img, params["crop_pos"], opt.crop_size)
                )
            )

    if opt.preprocess == "none":
        transform_list.append(
            transforms.Lambda(lambda img: __make_power_2(img, base=4, method=method))
        )

    if not opt.no_flip:
        if params is None:
            transform_list.append(transforms.RandomHorizontalFlip())
        elif params["flip"]:
            transform_list.append(
                transforms.Lambda(lambda img: __flip(img, params["flip"]))
            )

    if convert:
        transform_list += [transforms.ToTensor()]
        if grayscale:
            transform_list += [transforms.Normalize((0.5,), (0.5,))]
        else:
            transform_list += [transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    return transforms.Compose(transform_list)


def __make_power_2(img, base, method=Image.BICUBIC):
    ow, oh = img.size
    h = int(round(oh / base) * base)
    w = int(round(ow / base) * base)
    if (h == oh) and (w == ow):
        return img

    __print_size_warning(ow, oh, w, h)
    return img.resize((w, h), method)


def __scale_width(img, target_width, method=Image.BICUBIC):
    ow, oh = img.size
    if ow == target_width:
        return img
    w = target_width
    h = int(target_width * oh / ow)
    return img.resize((w, h), method)


def __crop(img, pos, size):
    ow, oh = img.size
    x1, y1 = pos
    tw = th = size
    if ow > tw or oh > th:
        return img.crop((x1, y1, x1 + tw, y1 + th))
    return img


def __flip(img, flip):
    if flip:
        return img.transpose(Image.FLIP_LEFT_RIGHT)
    return img


def __print_size_warning(ow, oh, w, h):
    """Print warning information about image size(only print once)"""
    if not hasattr(__print_size_warning, "has_printed"):
        print(
            "The image size needs to be a multiple of 4. "
            "The loaded image size was (%d, %d), so it was adjusted to "
            "(%d, %d). This adjustment will be done to all images "
            "whose sizes are not multiples of 4" % (ow, oh, w, h)
        )
        __print_size_warning.has_printed = True


class IEMOData(BaseDataset):
    # def __init__(self, opt, data_path, set_name, drop_rate, full_data=False):
    def __init__(self,config,opt,set_name):
        """IEMOCAP dataset reader
        set_name in ['trn', 'val', 'tst']
        """
        super().__init__(opt)

        # record & load basic settings
        cvNo = opt.cvNo
        self.set_name = set_name
        self.drop_rate = 0
        self.full_data = 1
        config = {
            "target_root": os.path.join(str(config.dataset_dir), "target"),
            "feature_root": str(config.dataset_dir),
        }
        self.norm_method = opt.norm_method
        self.corpus_name = opt.corpus_name
        # load feature
        self.A_type = opt.A_type
        self.all_A = h5py.File(
            os.path.join(config["feature_root"], "A", f"{self.A_type}.h5"), "r"
        )
        if self.A_type == "comparE":
            self.mean_std = h5py.File(
                os.path.join(config["feature_root"], "A", "comparE_mean_std.h5"), "r"
            )
            self.mean = (
                torch.from_numpy(self.mean_std[str(cvNo)]["mean"][()])
                .unsqueeze(0)
                .float()
            )
            self.std = (
                torch.from_numpy(self.mean_std[str(cvNo)]["std"][()])
                .unsqueeze(0)
                .float()
            )
        elif self.A_type == "comparE_raw":
            self.mean, self.std = self.calc_mean_std()

        self.V_type = opt.V_type
        self.all_V = h5py.File(
            os.path.join(config["feature_root"], "V", f"{self.V_type}.h5"), "r"
        )
        self.L_type = opt.L_type
        self.all_L = h5py.File(
            os.path.join(config["feature_root"], "L", f"{self.L_type}.h5"), "r"
        )

        # load dataset in memory
        if opt.in_mem:
            self.all_A = self.h5_to_dict(self.all_A)
            self.all_V = self.h5_to_dict(self.all_V)
            self.all_L = self.h5_to_dict(self.all_L)

        # load target
        label_path = os.path.join(
            config["target_root"], f"{cvNo}", f"{set_name}_label.npy"
        )
        int2name_path = os.path.join(
            config["target_root"], f"{cvNo}", f"{set_name}_int2name.npy"
        )
        self.label = np.load(label_path)
        if self.corpus_name == "IEMOCAP":
            self.label = np.argmax(self.label, axis=1)
        self.int2name = np.load(int2name_path)
        self.manual_collate_fn = True

    def __getitem__(self, index):
        int2name = self.int2name[index]
        if self.corpus_name == "IEMOCAP":
            int2name = int2name[0].decode()
        label = torch.tensor(self.label[index])
        # process A_feat
        A_feat = torch.from_numpy(self.all_A[int2name][()]).float()
        if self.A_type == "comparE" or self.A_type == "comparE_raw":
            A_feat = (
                self.normalize_on_utt(A_feat)
                if self.norm_method == "utt"
                else self.normalize_on_trn(A_feat)
            )
        # process V_feat
        V_feat = torch.from_numpy(self.all_V[int2name][()]).float()
        # process L_feat
        L_feat = torch.from_numpy(self.all_L[int2name][()]).float()
        X = (L_feat, A_feat, V_feat)
        missing_code = self.get_missing_mode()
        return X, label, missing_code

    def __len__(self):
        return len(self.label)

    def h5_to_dict(self, h5f):
        ret = {}
        for key in h5f.keys():
            ret[key] = h5f[key][()]
        return ret

    def normalize_on_utt(self, features):
        mean_f = torch.mean(features, dim=0).unsqueeze(0).float()
        std_f = torch.std(features, dim=0).unsqueeze(0).float()
        std_f[std_f == 0.0] = 1.0
        features = (features - mean_f) / std_f
        return features

    def normalize_on_trn(self, features):
        features = (features - self.mean) / self.std
        return features

    def get_dim(self):
        return (1024, 130, 342)

    def get_seq_len(self):
        return (22, 350, 50)

    def get_missing_mode(self):
        if self.full_data:
            return 6
        if random.random() < self.drop_rate:
            return random.randint(0, 5)
        else:
            return 6

    def calc_mean_std(self):
        utt_ids = [utt_id for utt_id in self.all_A.keys()]
        feats = np.array([self.all_A[utt_id] for utt_id in utt_ids])
        _feats = feats.reshape(-1, feats.shape[2])
        mean = np.mean(_feats, axis=0)
        std = np.std(_feats, axis=0)
        std[std == 0.0] = 1.0
        return mean, std

    def collate_fn(self, batch):
        max_length = 350
        A = [
            torch.cat(
                [
                    sample[0][1],
                    torch.zeros(
                        (max_length - len(sample[0][1]), sample[0][1].shape[1]),
                        device="cpu",
                    ),
                ]
            )
            for sample in batch
        ]
        V = [sample[0][2] for sample in batch]
        L = [sample[0][0] for sample in batch]
        A = pad_sequence(A, batch_first=True, padding_value=0)
        V = pad_sequence(V, batch_first=True, padding_value=0)
        L = pad_sequence(L, batch_first=True, padding_value=0)
        self.al = A.shape[1]
        self.vl = V.shape[1]
        self.ll = L.shape[1]

        label = torch.tensor([sample[1] for sample in batch])
        missing_code = torch.tensor([sample[2] for sample in batch])

        X = (L, A, V)

        return X, label, missing_code



def get_iemoloader(args):
    dataloaders = {}
    n_nums = []
    for split in ["train", "valid", "test"]:
        dataset = get_data(args, split)
        dataloaders[split] = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size,
            drop_last=False,
            collate_fn=dataset.collate_fn,
        )
        orig_dims = dataset.get_dim()
        n_nums.append(len(dataset))
        seq_len = dataset.get_seq_len()
    return dataloaders, orig_dims, n_nums, seq_len

def get_data(args,split):
    if split == "train":
        data = IEMOData(
            args,
            opt,
            set_name="trn",
        )
    elif split == "valid":
        data = IEMOData(
            args,
            opt,
            set_name="val",
        )
    elif split == "test":
        data = IEMOData(
            args,
            opt,
            set_name="tst",
        )
    return data