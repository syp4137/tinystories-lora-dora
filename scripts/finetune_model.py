import sys
import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

from bpe_tokenizer import BPETokenizer
from transformer_model import TinyStoriesConfig, TinyStoriesForCausalLM

# 1. Custome dataset class
class InstructionDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=256):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.eos_id = tokenizer.token2id.get('<eos>', 2)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        # 🌟 핵심: 포장지를 다 떼고, 프롬프트와 정답을 그냥 자연스러운 하나의 동화로 이어 붙입니다.
        prompt = f"{item['input']} {item['output']}"
        
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        input_ids.append(self.eos_id)
        
        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
        else:
            input_ids = input_ids + [0] * (self.max_length - len(input_ids))
            
        return torch.tensor(input_ids, dtype=torch.long)

def main():
    # --- Finetuning Hyperparameter ---
    base_model_path = 'best_model.pth'
    finetuned_model_path = 'finetuned_model.pth'
    dataset_path = 'patch_dataset_300.json'
    tokenizer_path = 'bpe_tokenizer_tinystories.pkl'
    
    batch_size = 8 
    epochs = 4
    learning_rate = 5e-5
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    # ------------------------------------------------
    
    print("Loading Tokenizer and Base Model...")
    tokenizer = BPETokenizer.load(tokenizer_path)
    
    # Config Load & initialization
    config_path = os.path.join(os.path.dirname(base_model_path), 'args.json')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            train_args = json.load(f)
        config = TinyStoriesConfig(
            vocab_size=len(tokenizer.token2id),
            hidden_size=train_args.get('hidden_size', 256),
            num_hidden_layers=train_args.get('num_layers', 4),
            num_attention_heads=train_args.get('num_heads', 8),
            max_position_embeddings=train_args.get('max_seq_len', 256),
            window_size=train_args.get('window_size', 256),
        )
    else:
        config = TinyStoriesConfig(vocab_size=len(tokenizer.token2id))

    model = TinyStoriesForCausalLM(config)
    model.load_state_dict(torch.load(base_model_path, map_location=device))
    model.to(device)
    model.train()

    print("Preparing Dataset and Optimizer...")
    dataset = InstructionDataset(dataset_path, tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # AdamW optimizer
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=0)

    print(f"Starting Fine-tuning for {epochs} epochs on {device}...")
    
    # Loop
    for epoch in range(epochs):
        total_loss = 0
        with tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}") as pbar:
            for batch in pbar:
                batch = batch.to(device)
                
                # 입력(x)과 정답(y) 분리: 다음 단어 예측이므로 x는 처음부터 n-1, y는 1부터 n
                x = batch[:, :-1]
                y = batch[:, 1:]
                
                optimizer.zero_grad()
                
                # 모델 순전파 (Forward)
                outputs = model(x)
                
                # 모델 반환값이 딕셔너리나 객체 형태인 경우 실제 logits 텐서만 추출
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                elif hasattr(outputs, 'logits'):
                    logits = outputs.logits
                else:
                    logits = outputs
                
                # 손실 계산 (Loss)
                loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                
                # 역전파 및 가중치 업데이트 (Backward & Step)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})
                
        avg_loss = total_loss / len(dataloader)
        print(f"✅ Epoch {epoch+1} Completed | Average Loss: {avg_loss:.4f}")

    # Save Finetuned model
    torch.save(model.state_dict(), finetuned_model_path)
    print(f"Fine-tuning Complete! Model saved as '{finetuned_model_path}'")

if __name__ == '__main__':
    main()