import torch


def clear_cache():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def adjust_state_dict_among_different_GPUs(pt_model, multi_gpus: bool):
    """
    Adjust the state_dict of a model trained on different GPUs to the current GPU setting.
    Load the model trained on multiple GPUs to one GPU or vice versa.
    :param pt_model: Dict, the model checkpoint
    :param multi_gpus: bool, whether the current setting is using multiple GPUs
    :return: the new state_dict
    """
    new_state_dict = {}
    # Check if the current setup is single GPU or multi_gpus is disabled
    single_gpu_or_disabled = torch.cuda.device_count() <= 1 or not multi_gpus
    # Check if the model was trained on multiple GPUs
    trained_on_multiple_gpus = pt_model['GPUs'] > 1
    
    if single_gpu_or_disabled and trained_on_multiple_gpus:  # trained on multiple GPUs but now only one
        for k, v in pt_model['model_state_dict'].items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v  # Remove 'module.' prefix
            else:
                new_state_dict[k] = v
    elif torch.cuda.device_count() > 1 and multi_gpus == True and pt_model['GPUs'] == 1:  # trained on one GPU but now multiple GPUs
        for k, v in pt_model['model_state_dict'].items():
            new_key = 'module.' + k  # Add `module.` prefix
            new_state_dict[new_key] = v
    else:
        new_state_dict = pt_model['model_state_dict']
    return new_state_dict


def adjust_state_dict(state_dict, trained_on_multi, using_multi):
    """处理多GPU与单GPU状态切换的state_dict"""
    new_state_dict = {}
    if not using_multi and trained_on_multi:  # 多GPU -> 单GPU
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        return new_state_dict
    elif using_multi and not trained_on_multi:  # 单GPU -> 多GPU
        for k, v in state_dict.items():
            new_state_dict['module.' + k] = v
        return new_state_dict
    else:
        return state_dict