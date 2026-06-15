# models/bert_classifier.py
import torch
import torch.nn as nn
from transformers import BertPreTrainedModel, BertModel, BertTokenizer
from typing import Dict, List, Tuple

class BERTTicketClassifier(BertPreTrainedModel):
    """BERT модель для классификации тикетов поддержки"""
    
    def __init__(self, config, num_labels: int = 6, dropout: float = 0.1):
        super().__init__(config)
        self.num_labels = num_labels
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.hidden_size, num_labels)
        self._init_weights(self.classifier)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor = None,
        labels: torch.Tensor = None
    ) -> Dict[str, torch.Tensor]:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # Используем [CLS] токен для классификации
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        output = {"logits": logits}
        
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)
            output["loss"] = loss
        
        return output

class TicketDataProcessor:
    """Обработка данных для BERT"""
    
    def __init__(self, model_name: str = "bert-base-multilingual-cased", max_length: int = 128):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        self.model_name = model_name
    
    def encode_texts(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """Токенизация текстов"""
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        return encodings