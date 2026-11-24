# -*- coding: UTF-8 -*-

import math
import os
import random
import string
import threading
import time
from functools import wraps
from typing import Tuple, Union, Literal, Callable
import psutil

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from numpy import asarray
from anndata import AnnData
from pandas import DataFrame
from scipy import sparse
from tqdm import tqdm

from yzm_file import StaticMethod
from yzm_log import Logger

from .. import util as ul
from ._constant_ import dense_data, sparse_data, sparse_matrix, matrix_data, number, collection, project_name

__name__: str = "util_core"


def file_method(name: str = None, is_verbose: bool = False) -> StaticMethod:
    """
    Create file method handler class
    
    Create a StaticMethod class instance based on the given name for handling file operations.
    If a name is provided, it will be combined with the project name as the handler file name;
    otherwise, only the project name will be used.
    
    Parameters
    ----------
    name : str, optional
        File handler name suffix, default is None
    is_verbose : bool, default is False
        Is log information displayed

    Returns
    -------
    StaticMethod
        Configured StaticMethod class instance
    """
    # Build handler file name: if name is provided, concatenate project name and name; otherwise use project name
    name = f"{project_name}_{name}" if name is not None else project_name
    log_file = os.path.join(ul.log_file_path, name)
    return StaticMethod(log_file=log_file, is_form_log_file=ul.is_form_log_file, is_verbose=is_verbose)


def log(name: str = None, level: str = "INFO") -> Logger:
    """
    Create log handler class
    
    Create a Logger class instance based on the given name for logging.
    If a name is provided, it will be combined with the project name as the log file name;
    otherwise, only the project name will be used.
    
    Parameters
    ----------
    name : str, optional
        Log handler name suffix, default is None
    level : str, optional
        Log printing level. Default is INFO.

    Returns
    -------
    Logger
        Configured Logger class instance
    """
    # Build log file name: if name is provided, concatenate project name and name; otherwise use project name
    name = f"{project_name}_{name}" if name is not None else project_name
    # Create and return Logger instance, specifying log file path and whether to format log file
    return Logger(name, log_path=os.path.join(ul.log_file_path, name), is_form_file=ul.is_form_log_file, level=level)


def track_with_memory(interval: float = 60) -> Callable:
    """
    Create memory tracking decorator
    
    Create a decorator function that records memory usage at fixed intervals during function execution.
    Returns the result, elapsed time, and memory list.

    Parameters
    ----------
    interval : float, optional
        Sampling interval (seconds), default is 60 seconds.

    Returns
    -------
    Callable
        Decorator function; when the wrapped function is called, it returns a dictionary containing:<br/>
        - 'result': the original function's return value.<br/>
        - 'time': function execution time (seconds) if is_monitor is True, otherwise None.<br/>
        - 'memory': list of sampled memory usage (bytes) if is_monitor is True, otherwise None.<br/>
    """

    def decorator(func) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> dict:
            process = psutil.Process(os.getpid())

            stop_monitor = False

            mem_list = []

            def monitor():
                nonlocal stop_monitor

                while not stop_monitor:
                    current_mem = process.memory_info().rss
                    mem_list.append(current_mem)

                    time.sleep(interval)

            t = threading.Thread(target=monitor, daemon=True)
            t.start()

            start_time = time.perf_counter()
            _result_ = func(*args, **kwargs)
            end_time = time.perf_counter()

            stop_monitor = True
            t.join()

            exec_time = end_time - start_time

            return {
                'result': _result_,
                'time': exec_time,
                'memory': mem_list
            }

        return wrapper

    return decorator


def to_dense(sm: matrix_data, is_array: bool = False) -> dense_data:
    """
    Convert sparse matrix to dense matrix
    
    Convert a sparse matrix to a dense matrix.
    If sm is None, return an empty dense matrix.
    If sm is a dense matrix, return it as is.
    If sm is a sparse matrix, return it converted to array form.
    
    Returns
    -------
    dense_data
        Converted dense matrix.
    """

    if sm is None:
        log(__name__).warning("The input matrix (sm parameter) is not feasible")
        return np.asmatrix([])

    if isinstance(sm, sparse_data):
        return np.array(sm.todense()) if is_array else sm.todense()

    dense_sm = sm.todense() if sparse.issparse(sm) else sm
    return np.array(dense_sm) if is_array else dense_sm


def to_sparse(dm: dense_data, way_callback=sparse.csr_matrix, is_matrix: bool = True) -> sparse_matrix:
    """
    Convert dense matrix to sparse matrix
    
    Convert a dense matrix.
    If dm is None, return an empty sparse matrix.
    If dm is a sparse matrix, return it as is.
    If dm is a dense matrix, return it converted to sparse form.
    
    Returns
    -------
    sparse_matrix
        Converted sparse matrix.
    """

    if dm is None:
        log(__name__).warning("The input matrix (dm parameter) is not feasible")
        return sparse.coo_matrix([])

    if isinstance(dm, dense_data):
        return way_callback(dm) if is_matrix else dm

    sparse_m = dm if sparse.issparse(dm) else way_callback(dm)
    return way_callback(sparse_m) if is_matrix else sparse_m


def sum_min_max(data: matrix_data, axis: int = 1) -> Tuple[number, number]:
    """
    Obtain the minimum/maximum sum of rows in the matrix
    
    Obtain the minimum/maximum sum of rows in the matrix.
    If data is None, return (0, 0).
    If data is a dense matrix, return the minimum/maximum sum of rows.
    If data is a sparse matrix, return the minimum/maximum sum of rows.
    
    Returns
    -------
    Tuple[number, number]
        Minimum value of rows, maximum value of rows.
    """
    rows, cols = data.shape

    if rows == 0 or cols == 0:
        return 0, 0

    rows_sum = list(np.array(data.sum(axis=axis)).flatten())
    return min(rows_sum), max(rows_sum)


def get_index(position: number, positions_list: list, is_sort: bool = True) -> Union[int, Tuple[int, int]]:
    """
    Search for position information. Similar to half search.
        If the position exists in the list, return the index.
        If it does not exist, return the index located between the two indexes.
    
    Parameters
    ----------
    position : number
        Position to search for.
    positions_list : list
        Position list.
    is_sort : bool, optional
        Whether to sort the list. Default is True.
    
    Returns
    -------
    Union[int, Tuple[int, int]]
        Position index.
    """

    if is_sort:
        positions_list.sort()

    # search
    position_size: int = len(positions_list)
    left, right = 0, position_size - 1

    while left <= right:
        mid = (left + right) // 2

        if positions_list[mid] == position:
            return mid
        elif positions_list[mid] > position:
            right = mid - 1
        else:
            left = mid + 1

    return right, left


def list_duplicate_set(data: list) -> list:
    """
    Append numbering to duplicate information.
    If data is None, return an empty list.
    If data is a list, return it as is.
    If data is a collection, return it converted to a list.
    
    Parameters
    ----------
    data : list
        Input data.
    
    Returns
    -------
    list
        Unique data with constant quantity.
    """

    if len(data) == len(set(data)):
        return data

    new_data = []
    range_data = range(len(data))

    is_warn: bool = False

    for i in range_data:

        # judge duplicate
        if data[i] not in new_data:
            new_data.append(data[i])
        else:
            j: int = 2

            while True:

                if not isinstance(data[i], str) and not is_warn:
                    log(__name__).warning("Convert non string types to string types.")
                    is_warn = True

                # format new index
                elem: str = data[i] + "+" + str(j)

                # Add index
                if elem not in new_data:
                    new_data.append(elem)
                    break

                j += 1

    return new_data


def get_sub_data(data: collection, size: int) -> collection:
    """
    Get sub data from a collection.

    Parameters
    ----------
    data : collection
        Input data.
    size : int
        Size of sub data.
    
    Returns
    -------
    collection
        Sub data.
    """

    # get information
    old_size = len(data)

    if size >= old_size:
        log(__name__).warning("The given size is greater than the original data size")
        return data

    old_data: list = data.copy()
    rate = size / old_size
    # add sub data
    new_data: list = []

    for i in range(size):
        new_data.append(old_data[math.floor(rate * i)])

    return new_data


def split_matrix(data: matrix_data, axis: Literal[0, 1] = 0, chunk_number: int = 1000) -> list:
    """
    Split a matrix into multiple parts.
    
    Parameters
    ----------
    data : matrix_data
        Input data.
    axis : Literal[0, 1], optional
        Axis to split the matrix. Default is 0.
    chunk_number : int, optional
        Number of parts to split the matrix. Default is 1000.
    
    Returns
    -------
    list
        Split data.
    """
    # get size
    new_data = to_dense(data, is_array=True)
    rows, cols = new_data.shape

    # get number
    total: int = rows if axis == 0 else cols

    # get split number
    split_number = total // chunk_number

    # Determine whether to divide equally
    tail_number = total % chunk_number
    if tail_number != 0:
        split_number += 1

    log(__name__).info(f"Divide the matrix into {split_number} parts")

    # Add data
    split_data_list = []
    for i in range(split_number):
        # set index
        start_index: int = i * chunk_number
        end_index: int = total if (i + 1) * chunk_number > total else (i + 1) * chunk_number
        split_data = new_data[start_index:end_index, :] if axis == 0 else new_data[:, start_index:end_index]
        split_data_list.append(split_data)

    return split_data_list


def merge_matrix(datas: list, axis: Literal[0, 1] = 0) -> matrix_data:
    """
    Merge multiple matrices into one matrix.
    
    Parameters
    ----------
    datas : list
        Input data.
    axis : Literal[0, 1], optional
        Axis to merge the matrices. Default is 0.
    
    Returns
    -------
    list
        Merged data.
    """
    # get size
    size = len(datas)
    range_size = range(size)

    # get row col
    constant: int = datas[0].shape[1] if axis == 0 else datas[0].shape[0]
    total: int = 0
    shapes: list = []

    # get chunk size
    for i in range_size:
        shape = datas[i].shape
        judge = shape[1] if axis == 0 else shape[0]

        # judge size
        if judge != constant:
            log(__name__).error("Inconsistent traits in the input dataset set.")
            raise ValueError("Inconsistent traits in the input dataset set.")

        total += shape[0] if axis == 0 else shape[1]
        shapes.append(shape)

    # format matrix
    matrix_shape = (total if axis == 0 else constant, constant if axis == 0 else total)
    log(__name__).info(f"Merge matrix {matrix_shape} shape")
    matrix: matrix_data = np.zeros(matrix_shape)

    # merge matrix
    col_record: int = 0
    for i in range_size:
        col_i = datas[i].shape[0] if axis == 0 else datas[i].shape[1]
        if axis == 0:
            matrix[col_record:col_record + col_i, :] = datas[i]
        else:
            matrix[:, col_record:col_record + col_i] = datas[i]
        col_record += col_i

    return matrix


def list_index(data: list) -> Tuple[list, collection]:
    """
    Get the index of each element in a list.
    
    Parameters
    ----------
    data : list
        Input data.
    
    Returns
    -------
    Tuple[list, collection]
        Index of each element in the list.
        Types of the elements in the list.
    """
    info: list = []

    size: int = len(data)

    types: asarray = np.unique(data)

    for type_ in types:
        type_info: list = []
        for i in range(size):
            if type_ == data[i]:
                type_info.append(i)
        info.append(set(type_info))

    return info, types


def numerical_bisection_step(min_value: float, max_value: float, step_length: float) -> Tuple[collection, int]:
    """
    Get the numerical bisection step.
    
    Parameters
    ----------
    min_value : float
        Minimum value of the step.
    max_value : float
        Maximum value of the step.
    step_length : float
        Step length of the bisection.
    
    Returns
    -------
    Tuple[collection, int]
        Numerical bisection step.
        Number of steps.
    """
    if min_value > max_value:
        log(__name__).error(f"`min_value` ({min_value}) must be smaller than `max_value` ({max_value}).")
        raise ValueError(f"`min_value` ({min_value}) must be smaller than `max_value` ({max_value}).")

    number_list: list = []

    i = 0
    while min_value <= max_value:
        number_list.append(min_value)
        i += 1
        min_value += step_length

    return number_list, i


def get_real_predict_label(
    df: DataFrame,
    map_groupby: Union[str, collection],
    groupby: str = "clusters",
    value: str = "value"
) -> Tuple[DataFrame, int, list]:
    """
    Get the real and predict label of the trait.
    
    Parameters
    ----------
    df : DataFrame
        Input data.
    map_groupby : Union[str, collection]
        Map of the cluster.
    groupby : str, optional
        Name of the column of the cluster. Default is "clusters".
    value : str, optional
        Name of the column of the value. Default is "value".
    
    Returns
    -------
    Tuple[DataFrame, int, list]
        Sorted DataFrame.
        Number of the cluster.
        List of the cluster.
    """
    df_sort: DataFrame = df.sort_values([value], ascending=False)

    # Obtain the type of positive set clustering corresponding to the trait
    cluster_list: list = []

    if isinstance(map_groupby, str):
        cluster_list.append(map_groupby)
    else:
        cluster_list = list(map_groupby)

    for c in cluster_list:
        if c not in df[groupby].unique():
            log(__name__).error(f"`{c}` is not in `{groupby}`.")
            raise ValueError(f"`{c}` is not in `{groupby}`.")

    # total label size
    total_size = df.shape[0]

    # true label size
    df_sort.insert(0, "true_label", 0)
    df_sort.loc[df_sort[df_sort[groupby].isin(cluster_list)].index, "true_label"] = 1

    # predict label size
    df_cluster = df[df[groupby].isin(cluster_list)].copy()
    df_cluster_size = df_cluster.shape[0]
    predict_label = list(np.ones(df_cluster_size))
    predict_label.extend(np.zeros(total_size - df_cluster_size))
    df_sort.insert(0, "predict_label", 0)
    df_sort.loc[:, "predict_label"] = np.array(predict_label).astype(int)

    return df_sort, df_cluster_size, cluster_list


def strings_map_numbers(str_list: list, start: int = 0) -> list:
    """
    Map strings to numerical values.
    
    Parameters
    ----------
    str_list : list
        Input strings.
    start : int, optional
        Start value of the mapping. Default is 0.
    
    Returns
    -------
    list
        Mapped numerical values.
    """
    # Create an empty dictionary to store the mapping of strings to numerical values
    mapping = {}

    # Traverse the list and assign a unique numerical value to each string
    for i, item in enumerate(set(str_list), start=start):  # 使用set去除重复项，并从1开始编号
        mapping[item] = i

    # Use list derivation to convert strings to corresponding numerical values
    numeric_list = [mapping[item] for item in str_list]

    return numeric_list


def generate_str(length: int = 10) -> str:
    """
    Generate a random string.
    
    Parameters
    ----------
    length : int, optional
        Length of the string. Default is 10.
    
    Returns
    -------
    str
        Random string.
    """
    return ''.join(random.choice(string.ascii_letters + string.digits) for _ in range(length))


def set_inf_value(matrix: matrix_data) -> None:
    """
    Set the infinite value of the matrix to the maximum value of the matrix.
    
    Parameters
    ----------
    matrix : matrix_data
        Input matrix.
    """
    # solve -Inf/Inf value
    matrix_inf = np.logical_and(np.isinf(matrix), matrix > 0)
    matrix__inf = np.logical_and(np.isinf(matrix), matrix < 0)

    # set inf
    if np.any(matrix_inf):
        matrix[matrix_inf] = np.max(matrix[~matrix_inf]) * 2

    # set -inf
    if np.any(matrix__inf):
        matrix[matrix__inf] = np.min(matrix[~matrix__inf]) / 2


def check_adata_get(adata: AnnData, layer: str = None, is_dense: bool = True, is_matrix: bool = False) -> AnnData:
    """
    Check if `layer` is in `.layers`, and instantiate a new AnnData with it as `.X`.
    
    Parameters
    ----------
    adata : AnnData
        Input AnnData object.
    layer : str, optional
        Layer of the data. Default is None.
    is_dense : bool, optional
        Whether to return dense matrix. Default is True.
    is_matrix : bool, optional
        Whether to return matrix. Default is False.
    
    Returns
    -------
    AnnData
        Data.
    """
    # judge input data
    if adata.shape[0] == 0:
        log(__name__).warning("Input data is empty")
        raise ValueError("Input data is empty")

    # get data
    data: AnnData = adata.copy()

    # judge layers
    if layer is not None:
        if layer not in list(data.layers):
            log(__name__).error(f"The value of the `layer`({layer}) parameter must be one of the keys in `adata.layers`.")
            raise ValueError(f"The value of the `layer`({layer}) parameter must be one of the keys in `adata.layers`.")

        data.X = to_dense(data.layers[layer], is_array=True) if is_dense \
            else to_sparse(data.layers[layer], is_matrix=is_matrix)
    else:
        data.X = to_dense(data.X, is_array=True) if is_dense else to_sparse(data.X, is_matrix=is_matrix)

    return data


def add_column_info(data: DataFrame, data_ref: DataFrame, need_col: str) -> DataFrame:
    """
    Map a specific column from data_ref to data aligned by index.

    Parameters
    ----------
    data : DataFrame
        Input DataFrame.
    data_ref : DataFrame, optional
        Reference DataFrame. Default is None.
    need_col : str
        A column that needs to be added

    Returns
    -------
    DataFrame
        DataFrame with `need_col` information.
    """
    new_data: DataFrame = data.copy()

    if data_ref is not None and need_col not in new_data.columns:

        new_data: DataFrame = pd.merge(new_data, data_ref, how="left", left_index=True, right_index=True)

        if "barcode_x" in new_data.columns:
            new_data["barcode"] = new_data["barcode_x"]
            new_data.drop("barcode_x", axis=1, inplace=True)

            if "barcode_y" in new_data.columns:
                new_data.drop("barcode_y", axis=1, inplace=True)

        if "barcodes_x" in new_data.columns:
            new_data["barcodes"] = new_data["barcodes_x"]
            new_data.drop("barcodes_x", axis=1, inplace=True)

            if "barcodes_y" in new_data.columns:
                new_data.drop("barcodes_y", axis=1, inplace=True)

    if need_col not in new_data.columns:
        log(__name__).error(f"`{need_col}` is not in `adata.obs.columns`.")
        raise ValueError(f"`{need_col}` is not in `columns` ({new_data.columns}).")

    return new_data


def check_gpu_availability(verbose: bool = False) -> bool:
    """
    Check the availability of GPU.
    
    Parameters
    ----------
    verbose : bool, optional
        Whether to print the information. Default is False.
    
    Returns
    -------
    bool
        Whether the GPU is available.

    Examples
    --------
    >>> import sciv
    >>>
    >>> availability = sciv.ul.check_gpu_availability()
    """
    available = torch.cuda.is_available()

    if verbose:

        if available:
            log(__name__).info("GPU is available.")
            log(__name__).info(f"Number of GPUs: {torch.cuda.device_count()}")
            log(__name__).info(f"GPU Name: {torch.cuda.get_device_name(torch.cuda.current_device())}")
        else:
            log(__name__).info("GPU is not available.")

    return available


def plot_start():
    """
    Start a plot.

    Returns
    -------
    fig : Figure
        Figure object.
    ax : Axes
        Axes object.
    """

    fig, ax = ul.fig, ul.ax

    if not fig:
        fig = plt.figure(figsize=(2, 2))

    if not ax:
        ax = plt.gca()

    plt.rcParams.update(ul.plot_rc_config)

    return fig, ax


def plot_end(
    title: str = None,
    x_name: str = None,
    y_name: str = None,
    output: str = None,
    show: bool = False,
    close: bool = True,
    dpi: float = 300
):
    """
    End a plot.
    
    Parameters
    ----------
    title : str, optional
        Title of the plot. Default is None.
    x_name : str, optional
        X-axis label. Default is None.
    y_name : str, optional
        Y-axis label. Default is None.
    output : str, optional
        Output file path. Default is None.
    show : bool, optional
        Whether to show the plot. Default is True.
    close : bool, optional
        Whether to close the plot. Default is False.
    dpi : float, optional
        DPI of the plot. Default is 300.
    
    Returns
    -------
    None
    """
    if title is not None:
        plt.title(title, fontsize=9)

    if x_name is not None:
        plt.xlabel(x_name, rotation=0)

    if y_name is not None:
        plt.ylabel(y_name, rotation=90)

    if output is not None:

        if output.endswith(".pdf"):
            plt.savefig(output, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
        elif output.endswith(".png") or output.endswith(".jpg") or output.endswith(".svg"):
            plt.savefig(output, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
        else:
            plt.savefig(f"{output}.png", dpi=dpi, bbox_inches='tight', pad_inches=0.1)

    if show:
        plt.show()

    if close:
        plt.close('all')


def generate_hex_colors(num_colors: int) -> list:
    """
    Generate random hex colors.
    
    Parameters
    ----------
    num_colors : int
        Number of colors to generate.
    
    Returns
    -------
    list
        List of random hex colors.

    Examples
    --------
    >>> import sciv
    >>>
    >>> colors3 = sciv.ul.generate_hex_colors(3)
    >>> colors5 = sciv.ul.generate_hex_colors(5)
    >>> print(f"Generate three colors: {colors3}")
    >>> print(f"Generate five colors: {colors5}")
    """
    colors = []

    while len(colors) < num_colors:
        color = "#{:02X}{:02X}{:02X}".format(
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255)
        )
        colors.append(color)

    return colors


def complete_ratio(
    df: DataFrame,
    value: str = "value",
    index_column: str = "id",
    groupby: str = "clusters",
    extra_columns: collection = None
) -> DataFrame:

    groupby_group = df.groupby([index_column, groupby], as_index=False).size()
    value_group = df.groupby([index_column, groupby, value], as_index=False).size()
    new_value_group = value_group.merge(groupby_group, on=[index_column, groupby], how="left")

    if extra_columns is not None:
        extra_columns = list(extra_columns)
        extra_columns.extend([index_column, groupby])
        new_value_group = new_value_group.merge(
            df[extra_columns].drop_duplicates(), on=[index_column, groupby], how="left"
        )

    # Completion
    id_list = list(set(new_value_group[index_column]))
    groupby_list = list(set(new_value_group[groupby]))
    value_list = [1.0, 0.0]
    total_size = len(id_list) * len(groupby_list) * len(value_list)

    if total_size != new_value_group.shape[0]:
        new_value_group_index = (
            new_value_group[index_column].astype(str) + "_"
            + new_value_group[groupby].astype(str) + "_"
            + new_value_group[value].astype(int).astype(str)
        )
        new_value_group.index = new_value_group_index
        new_value_group_index = list(new_value_group_index)

        trait_df: DataFrame = pd.DataFrame(columns=new_value_group.columns)

        # [id clusters  `column`  size_x size_y `extra_columns`]
        for _id_ in tqdm(id_list):

            for _groupby_ in groupby_list:

                for _value_ in value_list:

                    # At this point, it means that the enrichment effect is 1, while the non enrichment effect is 0,
                    # so it does not exist during grouping and needs to be added here
                    if (_id_ + "_" + _groupby_ + "_" + str(int(_value_))) not in new_value_group_index:
                        exit_value = 0 if int(_value_) == 1 else 1
                        exit_index = _id_ + "_" + _groupby_ + "_" + str(exit_value)
                        exit_data = new_value_group[new_value_group.index == exit_index]
                        exit_data.loc[exit_index, value] = _value_
                        exit_data.loc[exit_index, "size_x"] = 0
                        exit_data.index = [_id_ + "_" + _groupby_ + "_" + str(int(_value_))]
                        trait_df = pd.concat((trait_df, exit_data), axis=0)

        new_value_group = pd.concat((trait_df, new_value_group), axis=0)

    new_value_group["rate"] = new_value_group["size_x"] / new_value_group["size_y"]

    return new_value_group
