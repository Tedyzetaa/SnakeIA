#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import random
import json
import pickle
import os
from datetime import datetime

try:
    from config import NEURAL_NETWORK_CONFIG
except ImportError:
    NEURAL_NETWORK_CONFIG = {
        'input_nodes': 24,
        'hidden_nodes': 16,
        'output_nodes': 4,
        'activation_function': 'tanh'
    }


class NeuralNetwork:
    def __init__(self, input_nodes=None, hidden_nodes=None, output_nodes=None):
        self.input_nodes = input_nodes or NEURAL_NETWORK_CONFIG['input_nodes']
        self.hidden_nodes = hidden_nodes or NEURAL_NETWORK_CONFIG['hidden_nodes']
        self.output_nodes = output_nodes or NEURAL_NETWORK_CONFIG['output_nodes']
        self.creation_date = datetime.now()
        self.fitness = 0.0
        
        # Inicializa pesos
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Inicializa pesos com Xavier initialization"""
        # Pesos da camada de entrada para oculta
        self.weights_ih = np.random.randn(self.hidden_nodes, self.input_nodes) * np.sqrt(1.0 / self.input_nodes)
        # Pesos da camada oculta para saída
        self.weights_ho = np.random.randn(self.output_nodes, self.hidden_nodes) * np.sqrt(1.0 / self.hidden_nodes)
        # Bias
        self.bias_h = np.zeros((self.hidden_nodes, 1))
        self.bias_o = np.zeros((self.output_nodes, 1))
    
    def forward(self, inputs):
        """Propagação para frente"""
        try:
            # Converte inputs para array numpy
            inputs = np.array(inputs, ndmin=2).T
            
            # Camada oculta
            hidden = np.dot(self.weights_ih, inputs) + self.bias_h
            hidden = np.tanh(hidden)  # Função de ativação tanh
            
            # Camada de saída
            output = np.dot(self.weights_ho, hidden) + self.bias_o
            output = np.tanh(output)
            
            return output.flatten()
        except Exception as e:
            print(f"⚠️  Erro no forward: {e}")
            return np.zeros(self.output_nodes)
    
    def predict(self, inputs):
        """Faz predição e retorna a ação com maior valor"""
        outputs = self.forward(inputs)
        return np.argmax(outputs)
    
    def get_weights(self):
        """Retorna todos os pesos como um array 1D"""
        return np.concatenate([
            self.weights_ih.flatten(),
            self.weights_ho.flatten(),
            self.bias_h.flatten(),
            self.bias_o.flatten()
        ])
    
    def set_weights(self, weights):
        """Define os pesos a partir de um array 1D"""
        try:
            # Calcula os pontos de divisão
            ih_size = self.input_nodes * self.hidden_nodes
            ho_size = self.hidden_nodes * self.output_nodes
            bias_h_size = self.hidden_nodes
            bias_o_size = self.output_nodes
            
            # Divide os pesos
            start = 0
            end = ih_size
            self.weights_ih = weights[start:end].reshape((self.hidden_nodes, self.input_nodes))
            
            start = end
            end += ho_size
            self.weights_ho = weights[start:end].reshape((self.output_nodes, self.hidden_nodes))
            
            start = end
            end += bias_h_size
            self.bias_h = weights[start:end].reshape((self.hidden_nodes, 1))
            
            start = end
            end += bias_o_size
            self.bias_o = weights[start:end].reshape((self.output_nodes, 1))
            
        except Exception as e:
            print(f"⚠️  Erro no set_weights: {e}")
            self._initialize_weights()  # Re-inicializa em caso de erro
    
    def copy(self):
        """Cria uma cópia da rede neural"""
        copy_nn = NeuralNetwork(self.input_nodes, self.hidden_nodes, self.output_nodes)
        copy_nn.set_weights(self.get_weights())
        copy_nn.fitness = self.fitness
        return copy_nn
    
    def to_dict(self):
        """Converte a rede neural para dicionário"""
        return {
            'input_nodes': self.input_nodes,
            'hidden_nodes': self.hidden_nodes,
            'output_nodes': self.output_nodes,
            'weights_ih': self.weights_ih.tolist(),
            'weights_ho': self.weights_ho.tolist(),
            'bias_h': self.bias_h.tolist(),
            'bias_o': self.bias_o.tolist(),
            'fitness': self.fitness,
            'creation_date': self.creation_date.isoformat(),
            'metadata': {
                'total_parameters': len(self.get_weights()),
                'activation_function': 'tanh'
            }
        }
    
    @classmethod
    def from_dict(cls, data):
        """Cria uma rede neural a partir de um dicionário"""
        try:
            nn = cls(data['input_nodes'], data['hidden_nodes'], data['output_nodes'])
            nn.weights_ih = np.array(data['weights_ih'])
            nn.weights_ho = np.array(data['weights_ho'])
            nn.bias_h = np.array(data['bias_h'])
            nn.bias_o = np.array(data['bias_o'])
            nn.fitness = data.get('fitness', 0.0)
            nn.creation_date = datetime.fromisoformat(data.get('creation_date', datetime.now().isoformat()))
            return nn
        except Exception as e:
            print(f"⚠️  Erro no from_dict: {e}")
            return cls()  # Retorna rede neural padrão
    
    def save(self, filename, format='json'):
        """Salva a rede neural em um arquivo"""
        try:
            os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)
            
            if format == 'json':
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
            elif format == 'pickle':
                with open(filename, 'wb') as f:
                    pickle.dump(self.to_dict(), f)
            else:
                raise ValueError(f"Formato não suportado: {format}")
            
            print(f"💾 Modelo salvo em: {filename}")
            return True
            
        except Exception as e:
            print(f"❌ Erro ao salvar modelo: {e}")
            return False
    
    @classmethod
    def load(cls, filename, format='auto'):
        """Carrega uma rede neural de um arquivo"""
        try:
            if format == 'auto':
                if filename.endswith('.json'):
                    format = 'json'
                elif filename.endswith('.pkl') or filename.endswith('.pickle'):
                    format = 'pickle'
                else:
                    raise ValueError("Não foi possível determinar o formato do arquivo")
            
            if format == 'json':
                with open(filename, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            elif format == 'pickle':
                with open(filename, 'rb') as f:
                    data = pickle.load(f)
            else:
                raise ValueError(f"Formato não suportado: {format}")
            
            nn = cls.from_dict(data)
            print(f"📂 Modelo carregado de: {filename}")
            print(f"🏗️  Arquitetura: {nn.input_nodes}-{nn.hidden_nodes}-{nn.output_nodes}")
            print(f"🎯 Fitness: {nn.fitness:.2f}")
            return nn
            
        except FileNotFoundError:
            print(f"❌ Arquivo não encontrado: {filename}")
            return None
        except Exception as e:
            print(f"❌ Erro ao carregar modelo: {e}")
            return None
    
    def get_info(self):
        """Retorna informações sobre a rede neural"""
        weights = self.get_weights()
        return {
            'architecture': f"{self.input_nodes}-{self.hidden_nodes}-{self.output_nodes}",
            'total_parameters': len(weights),
            'weight_stats': {
                'mean': float(np.mean(weights)),
                'std': float(np.std(weights)),
                'min': float(np.min(weights)),
                'max': float(np.max(weights))
            },
            'fitness': self.fitness,
            'creation_date': self.creation_date.strftime("%Y-%m-%d %H:%M:%S")
        }


# Teste simples
if __name__ == "__main__":
    print("🧪 Teste da NeuralNetwork...")
    nn = NeuralNetwork()
    test_input = np.random.randn(24)
    output = nn.forward(test_input)
    print(f"Entrada: {len(test_input)}, Saída: {len(output)}")
    print(f"Pesos totais: {len(nn.get_weights())}")