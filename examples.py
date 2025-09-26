import numpy as np

def load_example_delphi_variant_1():
    evals = np.array([
        [2, 9, 7, 6, 6, 9, 9, 2, 10, 7],
        [5, 7, 6, 5, 9, 2, 3, 3, 5, 3],
        [6, 6, 5, 9, 5, 6, 2, 5, 5, 5],
        [8, 3, 3, 1, 2, 4, 4, 6, 2, 4],
        [10, 2, 4, 8, 3, 5, 5, 9, 8, 8],
    ], dtype=float)
    self_scores = np.array([9, 6, 8, 7, 10, 8, 10, 6, 8, 7], dtype=float)
    return evals, self_scores

def load_example_delphi_variant_15():
    evals = np.array([
        [1, 7, 8, 10, 7, 8, 5, 5, 9, 3], 
        [3, 4, 5, 8, 6, 4, 7, 8, 5, 7],
        [8, 3, 3, 5, 5, 5, 8, 4, 6, 2],
        [4, 2, 2, 3, 4, 6, 1, 2, 3, 5],
        [10, 10, 4, 9, 8, 10, 10, 5, 10, 6],
    ], dtype=float)
    self_scores = np.array([9, 8, 9, 7, 8, 7, 10, 9, 10, 7], dtype=float)
    return evals, self_scores

def load_example_ahp_task_2():
    criteria_names = ["Качество", "Сервис", "Цена"]
    alt_names = ["П1", "П2", "П3"]
    A_criteria = np.array([[1, 3, 1/5],[1/3, 1, 1/4],[5, 4, 1]], dtype=float)
    A_quality = np.array([[1, 1/3, 4],[3, 1, 1/2],[1/4, 2, 1]], dtype=float)
    A_service = np.array([[1, 3, 5],[1/3, 1, 1/6],[1/5, 6, 1]], dtype=float)
    A_price   = np.array([[1, 2, 1/3],[1/2, 1, 1/2],[3, 2, 1]], dtype=float)
    alt_mats = {"Качество": A_quality, "Сервис": A_service, "Цена": A_price}
    return criteria_names, alt_names, A_criteria, alt_mats