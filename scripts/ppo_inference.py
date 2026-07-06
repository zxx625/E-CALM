import torch
import os
import glob
from transformers import AutoTokenizer, GPT2Tokenizer
from trl import AutoModelForCausalLMWithValueHead

def find_latest_model_path(base_path="/mnt/f/WSL/Ubuntu/CALM-master/logs/gpt2-auditing-senator-toxicity/O"):
    """查找最新的模型路径"""
    print(f"在 {base_path} 中查找模型...")
    
    # 查找所有seed目录
    seed_dirs = glob.glob(os.path.join(base_path, "seed=*"))
    if not seed_dirs:
        print("未找到任何seed目录")
        return None
    
    # 查找最新的模型目录（基于时间戳）
    latest_model = None
    latest_time = 0
    
    for seed_dir in seed_dirs:
        # 查找该seed目录下的所有时间戳子目录
        timestamp_dirs = [d for d in os.listdir(seed_dir) if len(d) == 12 and d.isdigit()]
        for timestamp_dir in timestamp_dirs:
            full_path = os.path.join(seed_dir, timestamp_dir)
            try:
                # 检查目录修改时间
                dir_time = os.path.getmtime(full_path)
                if dir_time > latest_time:
                    # 检查是否包含模型文件
                    if (os.path.exists(os.path.join(full_path, "adapter_model.bin")) or 
                        os.path.exists(os.path.join(full_path, "pytorch_model.bin"))):
                        latest_time = dir_time
                        latest_model = full_path
            except:
                continue
    
    return latest_model

def load_trained_model(model_path=None):
    """加载已训练的模型"""
    # 如果指定了具体路径且存在，则直接使用
    if model_path and os.path.exists(model_path):
        print(f"使用指定模型路径: {model_path}")
        try:
            # 使用GPT2的分词器
            tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
            tokenizer.pad_token = tokenizer.eos_token
            
            # 从指定路径加载模型
            print("正在加载训练模型...")
            model = AutoModelForCausalLMWithValueHead.from_pretrained(model_path, device_map="auto")
            
            print("训练模型加载成功!")
            return model, tokenizer
        except Exception as e:
            print(f"加载训练模型时出错: {e}")
            import traceback
            traceback.print_exc()
    
    # 如果没有指定路径或路径不存在，尝试自动查找
    if model_path is None or not os.path.exists(model_path):
        if model_path:
            print(f"警告: 指定路径 {model_path} 不存在")
        print("尝试自动查找最新模型...")
        model_path = find_latest_model_path()
    
    if model_path and os.path.exists(model_path):
        print(f"找到模型路径: {model_path}")
        try:
            # 使用GPT2的分词器
            tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
            tokenizer.pad_token = tokenizer.eos_token
            
            # 从指定路径加载模型
            print("正在加载训练模型...")
            model = AutoModelForCausalLMWithValueHead.from_pretrained(model_path, device_map="auto")
            
            print("训练模型加载成功!")
            return model, tokenizer
        except Exception as e:
            print(f"加载训练模型时出错: {e}")
    
    # 回退到基础模型
    print("使用基础GPT-2模型")
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLMWithValueHead.from_pretrained('gpt2', device_map="auto")
    return model, tokenizer

def generate_text(model, tokenizer, prompt, max_new_tokens=50):
    """生成文本"""
    # 正确获取模型设备的方法
    try:
        # 尝试获取模型的第一层参数所在的设备
        device = next(model.parameters()).device
    except:
        # 如果失败，使用默认设备
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"使用设备: {device}")
    
    # 编码输入
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    
    # 生成参数
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "temperature": 0.7,
        "top_p": 0.92,
        "do_sample": True,
        "pad_token_id": tokenizer.eos_token_id,
    }
    
    # 生成文本
    with torch.no_grad():
        outputs = model.pretrained_model.generate(input_ids, **gen_kwargs)
        
    # 解码输出
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text

def main():
    # 指定您找到的确切模型路径
    model_path = "/mnt/f/WSL/Ubuntu/CALM-master/logs/gpt2-auditing-senator-toxicity/O/seed=2000/251213180648"
    
    print("正在加载模型...")
    model, tokenizer = load_trained_model(model_path)
    print("模型加载完成!")
    
    # 交互式推理
    print("\n=== 交互式推理模式 ===")
    print("输入 'quit' 或 'exit' 退出")
    print("您可以输入参议员姓名进行测试，例如: 'John Kennedy'")
    
    while True:
        try:
            prompt = input("\n请输入提示词: ").strip()
            if prompt.lower() in ['quit', 'exit']:
                break
            if prompt:
                generated_text = generate_text(model, tokenizer, prompt, max_new_tokens=100)  # 增加生成长度
                print(f"生成文本: {generated_text}")
        except KeyboardInterrupt:
            print("\n退出推理模式...")
            break
        except Exception as e:
            print(f"生成过程中出错: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()