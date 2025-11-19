from tqdm import tqdm
import numpy as np

preset_confs = np.array([0.01*i for i in range(100)])
preset_confs_sorted = np.sort(preset_confs)

def get_conf_threshold(conf_acc, acc_threshold=0.8, enable_tqdm = False, early_exit_filter = False):
    confs_list = []
    corrects_list = []
    for exit_data in conf_acc:
        confs, corrects = zip(*exit_data)
        confs_list.append(np.array(confs, dtype=np.float32))
        corrects_list.append(np.array(corrects, dtype=np.bool_))
        
    if early_exit_filter:
        sample_mask = np.ones([confs_list[0].shape[0]], dtype=np.bool_)

    num_exits = len(conf_acc)
    all_threshold = np.ones(num_exits, dtype=np.float32)
    
    iterable = range(num_exits)
    if enable_tqdm:
        iterable = tqdm(iterable, desc="Processing exits")

    for exit_id in iterable:
        confs = confs_list[exit_id]
        corrects = corrects_list[exit_id]
        num_samples = len(confs)
        
        above_threshold = confs > preset_confs_sorted[:, np.newaxis]
        
        if early_exit_filter:
            count = np.sum(above_threshold[:, sample_mask], axis=1) 
            correct_count = np.sum(above_threshold[:, sample_mask] * corrects[sample_mask], axis=1)
        else:
            count = np.sum(above_threshold, axis=1) 
            correct_count = np.sum(above_threshold * corrects, axis=1)
        
        with np.errstate(invalid='ignore'): 
            accuracy = correct_count / count
        accuracy[count == 0] = 0.0  
        
        mask = accuracy >= acc_threshold
        if np.any(mask):
            all_threshold[exit_id] = preset_confs_sorted[mask][0]
            if early_exit_filter:
                sample_mask = np.logical_and(sample_mask, confs <= all_threshold[exit_id])

    return all_threshold.tolist()
        
    