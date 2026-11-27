"""
src/train.py

Shared training loop for the BiLSTM model.

Will contain:
- Training function with epoch loop
- Validation evaluation per epoch
- Loss computation (CrossEntropyLoss)
- Optimizer (Adam) and learning rate scheduler
- Early stopping based on validation loss/metric
- Model checkpoint saving (best model)
- TensorBoard / logging integration
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from sklearn.metrics import f1_score
from tqdm import tqdm

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    save_path: Path,
    epochs: int = 50,
    patience: int = 3,
    lr: float = 1e-3
) -> dict:
    
    
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val_f1 = 0.0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_f1": []}    
    print(f"starting training for {epochs} epochs...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for ids, lengths, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            ids, lengths, labels = ids.to(device), lengths.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            logits = model(ids, lengths)
            loss = criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Update weights
            optimizer.step()
            
            train_loss += loss.item() * ids.size(0)
            
        avg_train_loss = train_loss / len(train_loader.dataset)
        
        # ==========================================
        # 2. Validation Phase
        # ==========================================
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for ids, lengths, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                ids, lengths, labels = ids.to(device), lengths.to(device), labels.to(device)
                
                logits = model(ids, lengths)
                loss = criterion(logits, labels)
                val_loss += loss.item() * ids.size(0)
                
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        avg_val_loss = val_loss / len(val_loader.dataset)
        val_f1 = f1_score(all_labels, all_preds, average="macro")
        
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_f1"].append(val_f1)
        
        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val F1: {val_f1:.4f}")
        
        # ==========================================
        # 3. Early Stopping & Saving Checkpoint
        # ==========================================
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
            print(f"🌟 New best model saved (F1: {best_val_f1:.4f})")
        else:
            patience_counter += 1
            print(f"⚠️ No improvement. Patience: {patience_counter}/{patience}")
            
            if patience_counter >= patience:
                print("🛑 Early stopping triggered! Model stopped improving.")
                break
    return history