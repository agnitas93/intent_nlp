import os
import sys
import torch
import types
import onnx
import tensorrt as trt
import shutil
import argparse
import numpy as np
import onnx_graphsurgeon as gs
from modelscope import snapshot_download
from funasr import AutoModel
from onnxsim import simplify
import tensorrt as trt

# ===================== 全局配置 =====================
CONFIG = {
    "model_repo": "iic/SenseVoiceSmall",
    "model_revision": "master",
    "model_save_dir": "./sensevoice_model",
    "onnx_final": "sensevoice_final.onnx",  # 只保留一个最终ONNX文件
    "engine_path": "./sensevoice.engine",
    "temp_onnx": "temp_sensevoice.onnx",    # 临时ONNX文件（转换用）
    "precision": "fp16",  # fp16/int8/fp32
    "max_workspace_size": 4 * 1024 * 1024 * 1024,  # 4GB
    "input_profile": [
        ("speech", (1, 10, 560), (1, 500, 560), (4, 2000, 560)),
        ("speech_lengths", (1,), (1,), (4,)),
        ("language", (1,), (1,), (4,))
    ]
}

# ===================== 新增：批量删除指定后缀文件 =====================
def delete_files_by_suffixes(suffixes, target_dir="."):
    """
    删除指定目录下所有指定后缀的文件
    :param suffixes: 后缀列表，如 [".onnx", ".onnx.data", ".engine"]
    :param target_dir: 目标目录，默认当前目录
    """
    if not os.path.exists(target_dir):
        return
    
    for file in os.listdir(target_dir):
        file_path = os.path.join(target_dir, file)
        if os.path.isfile(file_path):
            # 检查文件是否匹配指定后缀
            for suffix in suffixes:
                if file.endswith(suffix):
                    try:
                        os.remove(file_path)
                        print(f"  🗑️  删除旧文件: {file_path}")
                    except Exception as e:
                        print(f"  ⚠️  删除文件失败 {file_path}: {e}")
                    break

# ===================== 步骤1：下载模型 =====================
def download_sensevoice_model():
    """从ModelScope下载SenseVoiceSmall模型"""
    print("="*60)
    print("步骤1：下载SenseVoiceSmall模型")
    print("="*60)
    
    if os.path.exists(CONFIG["model_save_dir"]):
        print(f"✅ 模型目录已存在: {CONFIG['model_save_dir']}，跳过下载")
        return CONFIG["model_save_dir"]
    
    try:
        print(f"📥 正在下载模型: {CONFIG['model_repo']} (revision: {CONFIG['model_revision']})")
        model_dir = snapshot_download(
            CONFIG["model_repo"],
            revision=CONFIG["model_revision"],
            cache_dir=CONFIG["model_save_dir"]
        )
        print(f"✅ 模型下载完成: {model_dir}")
        return model_dir
    except Exception as e:
        raise RuntimeError(f"❌ 模型下载失败: {str(e)}")

# ===================== 步骤2：一次性导出并优化ONNX =====================
def export_and_optimize_onnx(model_dir):
    """一次性导出并优化ONNX文件，删除中间文件"""
    print("\n" + "="*60)
    print("步骤2：导出并优化ONNX模型（一次性完成）")
    print("="*60)
    
    # 增强版：删除所有onnx/onnx.data/engine后缀文件
    delete_files_by_suffixes([".onnx", ".onnx.data", ".engine"])
    
    # 加载模型
    print(f"🔧 加载模型: {model_dir}")
    model = AutoModel(
        model=model_dir,
        disable_update=True,
        device='cpu',
        trust_remote_code=True
    )
    sense_voice_model = model.model 
    sense_voice_model.eval()
    sense_voice_model.to('cpu')

    # 修复encode方法（注入语言embedding）
    def clean_encode(self, speech, speech_lengths, text, text_lengths, language, use_itn=False):
        language_query = self.embed(language).unsqueeze(1)
        input_features = speech + language_query
        encoder_out_tuple = self.encoder(input_features, speech_lengths)
        
        if isinstance(encoder_out_tuple, tuple):
            encoder_out = encoder_out_tuple[0]
            encoder_out_lens = encoder_out_tuple[1]
        else:
            encoder_out = encoder_out_tuple
            encoder_out_lens = speech_lengths
        return encoder_out, encoder_out_lens

    sense_voice_model.encode = types.MethodType(clean_encode, sense_voice_model)
    print("✅ 模型encode方法修复完成")

    # 定义推理包装器
    class SenseVoiceInference(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, speech, speech_lengths, language):
            enc, enc_len = self.model.encode(
                speech, speech_lengths, text=None, text_lengths=None,
                language=language, use_itn=False
            )
            logits = self.model.ctc.log_softmax(enc)
            return logits

    wrapper = SenseVoiceInference(sense_voice_model)

    # 构造dummy输入
    batch_size = 1
    seq_len = 100
    feature_dim = 560
    dummy_speech = torch.randn(batch_size, seq_len, feature_dim, device='cpu')
    dummy_len = torch.tensor([seq_len], dtype=torch.int32, device='cpu')
    dummy_lang = torch.tensor([0], dtype=torch.int32, device='cpu')

    # 导出原始ONNX到临时文件
    temp_raw_onnx = "temp_raw.onnx"
    print(f"📤 导出原始ONNX到临时文件")
    torch.onnx.export(
        wrapper,
        (dummy_speech, dummy_len, dummy_lang),
        temp_raw_onnx,
        input_names=['speech', 'speech_lengths', 'language'],
        output_names=['logits'],
        dynamic_axes={
            'speech': {0: 'batch', 1: 'time'},
            'speech_lengths': {0: 'batch'},
            'language': {0: 'batch'},
            'logits': {0: 'batch', 1: 'time'}
        },
        opset_version=18
    )

    # 简化ONNX
    print(f"🔍 简化ONNX模型")
    try:
        model_sim, check = simplify(temp_raw_onnx)
        if check:
            onnx.save(model_sim, CONFIG["temp_onnx"])
            print(f"✅ ONNX简化完成")
        else:
            raise RuntimeError("ONNX简化校验失败")
    except Exception as e:
        print(f"⚠️ ONNX简化失败: {e}")
        shutil.copy(temp_raw_onnx, CONFIG["temp_onnx"])
    finally:
        # 删除临时原始文件
        if os.path.exists(temp_raw_onnx):
            os.remove(temp_raw_onnx)

    # 修复ONNX中的类型问题
    print(f"🔧 修复ONNX类型问题")
    model_proto = onnx.load(CONFIG["temp_onnx"])
    graph = gs.import_onnx(model_proto)
    
    # 修复Less节点
    count = 0
    for node in graph.nodes:
        if node.op == "Less":
            input_0 = node.inputs[0]
            input_1 = node.inputs[1]
            
            if node.name == "node_lt" or input_1.dtype == np.int64:
                print(f"  🔧 修复Less节点: {node.name}")
                cast_output = gs.Variable(name=input_1.name + "_to_float", dtype=np.float32)
                cast_node = gs.Node(
                    op="Cast", 
                    inputs=[input_1], 
                    outputs=[cast_output],
                    attrs={"to": 1}  # 1 = FLOAT
                )
                graph.nodes.append(cast_node)
                node.inputs[1] = cast_output
                count += 1

    if count > 0:
        print(f"✅ 修复了{count}个Less节点")
    else:
        print("ℹ️ 未发现需要修复的Less节点")

    # 重构计算图并保存最终ONNX
    print(f"💾 保存最终ONNX文件: {CONFIG['onnx_final']}")
    graph.cleanup().toposort()
    final_model = gs.export_onnx(graph)
    
    # 保存最终ONNX
    onnx.save(
        final_model, 
        CONFIG["onnx_final"], 
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=CONFIG["onnx_final"] + ".data",
        size_threshold=1024,
        convert_attribute=False
    )
    
    # 删除临时文件
    if os.path.exists(CONFIG["temp_onnx"]):
        os.remove(CONFIG["temp_onnx"])
        data_file = CONFIG["temp_onnx"] + ".data"
        if os.path.exists(data_file):
            os.remove(data_file)
    
    # 验证最终文件
    if os.path.exists(CONFIG["onnx_final"]):
        file_size = os.path.getsize(CONFIG["onnx_final"]) / (1024*1024)
        print(f"✅ 最终ONNX保存成功: {CONFIG['onnx_final']} ({file_size:.2f} MB)")
        return CONFIG["onnx_final"]
    else:
        raise RuntimeError("最终ONNX文件保存失败")

# ===================== 步骤3：构建TensorRT引擎 =====================
def build_tensorrt_engine(onnx_path):
    """从修复后的ONNX构建TensorRT引擎"""
    print("\n" + "="*60)
    print("步骤3：构建TensorRT引擎")
    print("="*60)
    
    # 二次修复ONNX（兼容TensorRT解析）
    print(f"🔧 二次修复ONNX以兼容TensorRT")
    try:
        # 直接处理最终ONNX，避免额外临时文件
        temp_onnx = "temp_trt_fixed.onnx"
        fix_onnx_elementwise_type(onnx_path, temp_onnx)
    except Exception as e:
        raise RuntimeError(f"❌ ONNX二次修复失败: {str(e)}")

    # 初始化TensorRT
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    config = builder.create_builder_config()

    # 解析ONNX
    print(f"🔍 解析修复后的ONNX")
    with open(temp_onnx, 'rb') as f:
        if not parser.parse(f.read()):
            error_msg = "\n".join([parser.get_error(i) for i in range(parser.num_errors)])
            # 清理临时文件
            if os.path.exists(temp_onnx):
                os.remove(temp_onnx)
            raise RuntimeError(f"❌ ONNX解析失败:\n{error_msg}")
    print("✅ ONNX解析成功")

    # 删除临时文件
    if os.path.exists(temp_onnx):
        os.remove(temp_onnx)

    # 打印输入信息
    print("\n📋 模型输入信息:")
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        print(f"  输入{i+1}: {inp.name} | 维度: {inp.shape} | 类型: {inp.dtype}")

    # 设置优化Profile
    print("\n🔧 设置动态形状Profile")
    profile = builder.create_optimization_profile()
    for input_name, min_shape, opt_shape, max_shape in CONFIG["input_profile"]:
        target_input = None
        for i in range(network.num_inputs):
            if network.get_input(i).name == input_name:
                target_input = network.get_input(i)
                break
        
        if target_input is None:
            print(f"⚠️ 未找到输入{input_name}，跳过Profile设置")
            continue
        
        if len(target_input.shape) != len(min_shape):
            raise RuntimeError(f"❌ 输入{input_name}维度不匹配: 模型{len(target_input.shape)}维 vs 配置{len(min_shape)}维")
        
        profile.set_shape(input_name, min_shape, opt_shape, max_shape)
        print(f"  {input_name}: Min={min_shape} | Opt={opt_shape} | Max={max_shape}")
    
    config.add_optimization_profile(profile)

    # 设置精度
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, CONFIG["max_workspace_size"])
    if CONFIG["precision"] == "fp16" and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print(f"\n✅ 启用FP16精度加速")
    elif CONFIG["precision"] == "int8" and builder.platform_has_fast_int8:
        config.set_flag(trt.BuilderFlag.INT8)
        print(f"\n✅ 启用INT8精度加速")
    else:
        print(f"\nℹ️ 使用FP32精度 (不支持{CONFIG['precision']})")

    # 构建引擎
    print("\n🚀 开始构建TensorRT引擎 (可能需要数分钟)...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("❌ 引擎构建失败")

    # 保存引擎
    engine_dir = os.path.dirname(CONFIG["engine_path"])
    if engine_dir and not os.path.exists(engine_dir):
        os.makedirs(engine_dir, exist_ok=True)
    
    with open(CONFIG["engine_path"], "wb") as f:
        f.write(serialized_engine)
    
    # 打印结果
    engine_size = os.path.getsize(CONFIG["engine_path"]) / (1024*1024)
    print(f"\n🎉 引擎构建完成！")
    print(f"📁 引擎文件: {CONFIG['engine_path']}")
    print(f"📏 文件大小: {engine_size:.2f} MB")

# ===================== 辅助函数：修复ElementWise类型 =====================
def fix_onnx_elementwise_type(onnx_input_path, onnx_output_path):
    """修复ONNX中ElementWise算子类型不匹配问题"""
    model = onnx.load(onnx_input_path)
    graph = model.graph
    modified = False

    for node_idx, node in enumerate(graph.node):
        if node.op_type != "Less":
            continue
        
        input_names = list(node.input)
        if len(input_names) < 2:
            continue

        # 获取输入类型映射
        input_type_map = {}
        for init in graph.initializer:
            if init.name in input_names:
                input_type_map[init.name] = init.data_type
        for vi in graph.value_info:
            if vi.name in input_names and vi.type.tensor_type.elem_type != 0:
                input_type_map[vi.name] = vi.type.tensor_type.elem_type
        for inp in graph.input:
            if inp.name in input_names and inp.type.tensor_type.elem_type != 0:
                input_type_map[inp.name] = inp.type.tensor_type.elem_type

        valid_inputs = [(n, t) for n, t in input_type_map.items() if n in input_names]
        if len(valid_inputs) < 2:
            continue

        # 检查类型混合
        float32 = onnx.TensorProto.FLOAT
        int64 = onnx.TensorProto.INT64
        has_float32 = any(t == float32 for _, t in valid_inputs)
        has_int64 = any(t == int64 for _, t in valid_inputs)

        if has_float32 and has_int64:
            # 插入Cast节点
            for inp_name, dtype in valid_inputs:
                if dtype == int64:
                    cast_out = f"{inp_name}_cast_to_float32"
                    cast_node = onnx.helper.make_node(
                        "Cast", inputs=[inp_name], outputs=[cast_out], to=float32
                    )
                    graph.node.insert(node_idx, cast_node)
                    node_idx += 1
                    
                    # 修改Less输入
                    idx = input_names.index(inp_name)
                    node.input[idx] = cast_out
                    modified = True
                    print(f"  修复Less节点{node.name}: {inp_name}(Int64)→Float32")

    # 保存修复结果
    if modified:
        onnx.save(model, onnx_output_path)
        onnx.checker.check_model(onnx_output_path)
    else:
        shutil.copy(onnx_input_path, onnx_output_path)

# ===================== 主函数 =====================
def main():
    parser = argparse.ArgumentParser(description="SenseVoice模型转TensorRT全流程")
    parser.add_argument("--precision", choices=["fp32", "fp16", "int8"], 
                        default=CONFIG["precision"], help="TensorRT精度模式")
    parser.add_argument("--model-dir", default="/workspaces/isaac_ros-dev/isaac_ros_assets/model/stt/models/iic/SenseVoiceSmall", help="自定义模型目录（跳过下载）")
    parser.add_argument("--clean", action="store_true", help="清理所有中间文件")
    args = parser.parse_args()

    # 更新配置
    CONFIG["precision"] = args.precision

    # 清理选项（增强版：删除所有指定后缀文件）
    if args.clean:
        print("🧹 清理所有指定后缀文件...")
        delete_files_by_suffixes([".onnx", ".onnx.data", ".engine"])
        print("✅ 清理完成")
        return

    try:
        # 前置操作：先删除所有旧的onnx/onnx.data/engine文件
        print("🧹 清理旧的ONNX/Engine文件...")
        delete_files_by_suffixes([".onnx", ".onnx.data", ".engine"])
        
        # 步骤1：下载模型
        model_dir = args.model_dir or download_sensevoice_model()
        
        # 步骤2：一次性导出并优化ONNX
        final_onnx_path = export_and_optimize_onnx(model_dir)
        
        # 步骤3：构建TensorRT引擎
        build_tensorrt_engine(final_onnx_path)

        print("\n" + "="*60)
        print("🎯 全流程执行完成！")
        print(f"📌 最终ONNX文件: {CONFIG['onnx_final']}")
        print(f"📌 TensorRT引擎: {CONFIG['engine_path']}")
        print("="*60)

    except Exception as e:
        print(f"\n❌ 执行失败: {str(e)}")
        import traceback
        traceback.print_exc()
        
        # 清理临时文件
        delete_files_by_suffixes([".onnx", ".onnx.data", ".engine"])
        sys.exit(1)

if __name__ == "__main__":
    main()