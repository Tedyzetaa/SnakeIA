#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import pickle
import glob
import numpy as np
from datetime import datetime

try:
    from config import MODEL_CONFIG
    from neural_network import NeuralNetwork
except ImportError:
    # Configurações padrão caso import falhe
    MODEL_CONFIG = {
        'save_dir': 'saved_models',
        'model_format': 'json',
        'auto_save_frequency': 10,
        'max_saved_models': 5
    }


class ModelManager:
    def __init__(self, save_dir=None):
        self.save_dir = save_dir or MODEL_CONFIG['save_dir']
        self.model_format = MODEL_CONFIG['model_format']
        self.max_saved_models = MODEL_CONFIG['max_saved_models']
        
        # Cria diretório se não existir
        os.makedirs(self.save_dir, exist_ok=True)
        print(f"✅ Gerenciador de modelos inicializado: {self.save_dir}")
    
    def generate_model_filename(self, generation=None, fitness=None, prefix="snake_ai"):
        """Gera um nome de arquivo para o modelo"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if generation is not None and fitness is not None:
            filename = f"{prefix}_gen{generation:04d}_fit{fitness:.2f}_{timestamp}"
        else:
            filename = f"{prefix}_{timestamp}"
        
        if self.model_format == 'json':
            return os.path.join(self.save_dir, f"{filename}.json")
        else:
            return os.path.join(self.save_dir, f"{filename}.pkl")
    
    def save_model(self, neural_network, generation=None, fitness=None, description=""):
        """Salva um modelo com metadados"""
        try:
            if fitness is not None:
                neural_network.fitness = fitness
            
            filename = self.generate_model_filename(generation, fitness)
            success = neural_network.save(filename, self.model_format)
            
            if not success:
                return None
            
            # Salva metadados adicionais
            metadata = {
                'description': description,
                'generation': generation,
                'fitness': fitness,
                'save_time': datetime.now().isoformat(),
                'architecture': f"{neural_network.input_nodes}-{neural_network.hidden_nodes}-{neural_network.output_nodes}"
            }
            
            metadata_file = filename.replace('.json', '_metadata.json').replace('.pkl', '_metadata.json')
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            self._cleanup_old_models()
            return filename
            
        except Exception as e:
            print(f"❌ Erro ao salvar modelo: {e}")
            return None
    
    def export_model(self, neural_network, export_format="all", filename=None):
        """Exporta a rede neural em formatos específicos para uso externo"""
        try:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                base_filename = f"snake_ai_export_{timestamp}"
            else:
                base_filename = filename
            
            export_dir = "exported_models"
            os.makedirs(export_dir, exist_ok=True)
            
            exported_files = []
            
            # Exportação em formato JSON simples
            if export_format in ["json", "all"]:
                json_data = {
                    'architecture': {
                        'input_nodes': neural_network.input_nodes,
                        'hidden_nodes': neural_network.hidden_nodes,
                        'output_nodes': neural_network.output_nodes
                    },
                    'weights': {
                        'weights_ih': neural_network.weights_ih.tolist(),
                        'weights_ho': neural_network.weights_ho.tolist(),
                        'bias_h': neural_network.bias_h.tolist(),
                        'bias_o': neural_network.bias_o.tolist()
                    },
                    'metadata': {
                        'fitness': neural_network.fitness,
                        'export_date': datetime.now().isoformat(),
                        'total_parameters': len(neural_network.get_weights()),
                        'activation_function': 'tanh'
                    }
                }
                
                json_filename = os.path.join(export_dir, f"{base_filename}.json")
                with open(json_filename, 'w', encoding='utf-8') as f:
                    json.dump(json_data, f, indent=2, ensure_ascii=False)
                exported_files.append(json_filename)
                print(f"📤 JSON exportado: {json_filename}")
            
            # Exportação em formato NumPy
            if export_format in ["numpy", "all"]:
                np_data = {
                    'weights_ih': neural_network.weights_ih,
                    'weights_ho': neural_network.weights_ho,
                    'bias_h': neural_network.bias_h,
                    'bias_o': neural_network.bias_o,
                    'architecture': np.array([
                        neural_network.input_nodes,
                        neural_network.hidden_nodes, 
                        neural_network.output_nodes
                    ])
                }
                
                np_filename = os.path.join(export_dir, f"{base_filename}.npz")
                np.savez(np_filename, **np_data)
                exported_files.append(np_filename)
                print(f"📤 NumPy exportado: {np_filename}")
            
            # Exportação em formato binário (para C++/outras linguagens)
            if export_format in ["binary", "all"]:
                # Formato binário simples: arquivo de pesos brutos
                weights = neural_network.get_weights()
                binary_filename = os.path.join(export_dir, f"{base_filename}.bin")
                
                with open(binary_filename, 'wb') as f:
                    # Escreve arquitetura (3 int32)
                    np.array([neural_network.input_nodes, neural_network.hidden_nodes, 
                             neural_network.output_nodes], dtype=np.int32).tofile(f)
                    # Escreve pesos (float32)
                    weights.astype(np.float32).tofile(f)
                
                exported_files.append(binary_filename)
                print(f"📤 Binário exportado: {binary_filename}")
                
                # Cria arquivo de cabeçalho para C++
                header_filename = os.path.join(export_dir, f"{base_filename}.h")
                self._create_cpp_header(neural_network, header_filename, base_filename)
                exported_files.append(header_filename)
                print(f"📤 Cabeçalho C++ exportado: {header_filename}")
            
            # Exportação em formato Python para uso direto
            if export_format in ["python", "all"]:
                python_filename = os.path.join(export_dir, f"{base_filename}.py")
                self._create_python_module(neural_network, python_filename, base_filename)
                exported_files.append(python_filename)
                print(f"📤 Módulo Python exportado: {python_filename}")
            
            # Cria um arquivo README com informações
            readme_filename = os.path.join(export_dir, f"README_{base_filename}.txt")
            self._create_readme(neural_network, readme_filename, exported_files)
            exported_files.append(readme_filename)
            
            print(f"✅ Exportação concluída! {len(exported_files)} arquivos criados em '{export_dir}'")
            return exported_files
            
        except Exception as e:
            print(f"❌ Erro na exportação: {e}")
            return []
    
    def _create_cpp_header(self, neural_network, filename, model_name):
        """Cria um arquivo de cabeçalho C++ para uso em outros projetos"""
        weights = neural_network.get_weights()
        
        header_content = f'''// Snake AI Neural Network - Auto-generated header
// Model: {model_name}
// Architecture: {neural_network.input_nodes}-{neural_network.hidden_nodes}-{neural_network.output_nodes}
// Fitness: {neural_network.fitness:.2f}
// Export date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

#ifndef SNAKE_AI_{model_name.upper()}_H
#define SNAKE_AI_{model_name.upper()}_H

#include <vector>
#include <cmath>

class SnakeAI {{
private:
    // Network architecture
    static const int INPUT_NODES = {neural_network.input_nodes};
    static const int HIDDEN_NODES = {neural_network.hidden_nodes};
    static const int OUTPUT_NODES = {neural_network.output_nodes};
    
    // Weights and biases
    float weights_ih[HIDDEN_NODES][INPUT_NODES] = {self._format_cpp_array(neural_network.weights_ih)};
    float weights_ho[OUTPUT_NODES][HIDDEN_NODES] = {self._format_cpp_array(neural_network.weights_ho)};
    float bias_h[HIDDEN_NODES] = {self._format_cpp_array(neural_network.bias_h.flatten())};
    float bias_o[OUTPUT_NODES] = {self._format_cpp_array(neural_network.bias_o.flatten())};
    
    // Activation function (tanh)
    float tanh_activation(float x) {{
        return std::tanh(x);
    }}

public:
    // Predict function
    int predict(const float input[INPUT_NODES]) {{
        float hidden[HIDDEN_NODES] = {{0}};
        float output[OUTPUT_NODES] = {{0}};
        
        // Input to hidden layer
        for (int i = 0; i < HIDDEN_NODES; i++) {{
            for (int j = 0; j < INPUT_NODES; j++) {{
                hidden[i] += input[j] * weights_ih[i][j];
            }}
            hidden[i] += bias_h[i];
            hidden[i] = tanh_activation(hidden[i]);
        }}
        
        // Hidden to output layer
        for (int i = 0; i < OUTPUT_NODES; i++) {{
            for (int j = 0; j < HIDDEN_NODES; j++) {{
                output[i] += hidden[j] * weights_ho[i][j];
            }}
            output[i] += bias_o[i];
            output[i] = tanh_activation(output[i]);
        }}
        
        // Find best action
        int best_action = 0;
        float best_value = output[0];
        for (int i = 1; i < OUTPUT_NODES; i++) {{
            if (output[i] > best_value) {{
                best_value = output[i];
                best_action = i;
            }}
        }}
        
        return best_action;
    }}
    
    // Get network info
    void getInfo(int& input_nodes, int& hidden_nodes, int& output_nodes) {{
        input_nodes = INPUT_NODES;
        hidden_nodes = HIDDEN_NODES;
        output_nodes = OUTPUT_NODES;
    }}
}};

#endif // SNAKE_AI_{model_name.upper()}_H
'''
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(header_content)
    
    def _format_cpp_array(self, array):
        """Formata um array numpy para sintaxe C++"""
        if len(array.shape) == 1:
            return "{" + ", ".join(f"{x:.6f}f" for x in array) + "}"
        else:
            rows = []
            for row in array:
                rows.append("{" + ", ".join(f"{x:.6f}f" for x in row) + "}")
            return "{" + ", ".join(rows) + "}"
    
    def _create_python_module(self, neural_network, filename, model_name):
        """Cria um módulo Python independente"""
        module_content = f'''#!/usr/bin/env python3
"""
Snake AI Neural Network - Auto-generated module
Model: {model_name}
Architecture: {neural_network.input_nodes}-{neural_network.hidden_nodes}-{neural_network.output_nodes}
Fitness: {neural_network.fitness:.2f}
Export date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
"""

import numpy as np

class SnakeAI:
    def __init__(self):
        self.input_nodes = {neural_network.input_nodes}
        self.hidden_nodes = {neural_network.hidden_nodes}
        self.output_nodes = {neural_network.output_nodes}
        self.fitness = {neural_network.fitness}
        
        # Initialize weights from trained model
        self.weights_ih = np.array({neural_network.weights_ih.tolist()})
        self.weights_ho = np.array({neural_network.weights_ho.tolist()})
        self.bias_h = np.array({neural_network.bias_h.tolist()})
        self.bias_o = np.array({neural_network.bias_o.tolist()})
    
    def predict(self, inputs):
        """Make prediction based on input state"""
        inputs = np.array(inputs, ndmin=2).T
        
        # Hidden layer
        hidden = np.dot(self.weights_ih, inputs) + self.bias_h
        hidden = np.tanh(hidden)
        
        # Output layer  
        output = np.dot(self.weights_ho, hidden) + self.bias_o
        output = np.tanh(output)
        
        return np.argmax(output.flatten())
    
    def get_info(self):
        """Get network information"""
        return {{
            'architecture': f"{neural_network.input_nodes}-{neural_network.hidden_nodes}-{neural_network.output_nodes}",
            'fitness': {neural_network.fitness},
            'total_parameters': {len(neural_network.get_weights())}
        }}

# Usage example:
if __name__ == "__main__":
    # Create AI instance
    ai = SnakeAI()
    
    # Example input (24 features as in Snake game)
    example_input = [0] * 24
    
    # Get prediction
    action = ai.predict(example_input)
    print(f"Predicted action: {{action}}")
    print(f"Model info: {{ai.get_info()}}")
'''
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(module_content)
    
    def _create_readme(self, neural_network, filename, exported_files):
        """Cria arquivo README com instruções"""
        readme_content = f'''Snake AI Neural Network Export
===============================

Model Information:
------------------
- Architecture: {neural_network.input_nodes}-{neural_network.hidden_nodes}-{neural_network.output_nodes}
- Fitness: {neural_network.fitness:.2f}
- Total Parameters: {len(neural_network.get_weights())}
- Export Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

Exported Files:
---------------
{chr(10).join(f"- {os.path.basename(f)}" for f in exported_files)}

Usage Instructions:
------------------

1. JSON Format:
   - Contains weights in JSON format
   - Easy to read and parse in any language
   - Use for web applications or simple integrations

2. NumPy Format (.npz):
   - Load in Python: data = np.load('file.npz')
   - Access weights: data['weights_ih'], data['weights_ho'], etc.
   - Best for Python applications

3. Binary Format:
   - Raw binary data for maximum performance
   - First 12 bytes: architecture (3 x int32)
   - Remaining: weights as float32
   - Ideal for C++/embedded systems

4. C++ Header:
   - Ready-to-use C++ class
   - Simply include in your C++ project
   - Use: SnakeAI ai; int action = ai.predict(input_array);

5. Python Module:
   - Standalone Python class
   - No dependencies except NumPy
   - Use: from model import SnakeAI; ai = SnakeAI()

Input Format (24 features):
---------------------------
The neural network expects 24 input features representing the game state:
- 4 features: Food direction (left, right, up, down)
- 4 features: Current snake direction  
- 16 features: Danger detection in 8 directions (wall/body for each direction)

Output Actions (4 possible):
---------------------------
0: Move LEFT
1: Move RIGHT  
2: Move UP
3: Move DOWN

Notes:
------
- Activation function: tanh for both hidden and output layers
- Use argmax on output to get the best action
- Inputs should be normalized (0 or 1)
'''
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(readme_content)
    
    def load_latest_model(self):
        """Carrega o modelo mais recente"""
        models = self.list_saved_models()
        
        if not models:
            print("📭 Nenhum modelo salvo encontrado.")
            return None
        
        # Retorna o primeiro da lista (já ordenado por fitness)
        return NeuralNetwork.load(models[0]['filename'])
    
    def load_best_model(self):
        """Carrega o modelo com melhor fitness"""
        models = self.list_saved_models()
        if not models:
            return None
        
        # A lista já está ordenada por fitness (decrescente)
        best_model = models[0]
        return NeuralNetwork.load(best_model['filename'])
    
    def load_model_by_index(self, index):
        """Carrega um modelo pelo índice na lista"""
        models = self.list_saved_models()
        if not models or index < 0 or index >= len(models):
            return None
        
        return NeuralNetwork.load(models[index]['filename'])
    
    def list_saved_models(self):
        """Lista todos os modelos salvos"""
        if self.model_format == 'json':
            pattern = os.path.join(self.save_dir, "*.json")
        else:
            pattern = os.path.join(self.save_dir, "*.pkl")
        
        model_files = glob.glob(pattern)
        
        # Filtra apenas arquivos de modelo (não metadata)
        model_files = [f for f in model_files if not f.endswith('_metadata.json')]
        
        models = []
        for model_file in model_files:
            try:
                # Tenta carregar metadados
                metadata_file = model_file.replace('.json', '_metadata.json').replace('.pkl', '_metadata.json')
                if os.path.exists(metadata_file):
                    with open(metadata_file, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)
                else:
                    # Se não há metadados, tenta carregar o modelo para obter informações
                    try:
                        nn = NeuralNetwork.load(model_file)
                        if nn:
                            metadata = {
                                'fitness': nn.fitness,
                                'generation': 'unknown',
                                'description': 'No metadata',
                                'architecture': f"{nn.input_nodes}-{nn.hidden_nodes}-{nn.output_nodes}"
                            }
                        else:
                            metadata = {
                                'fitness': 0.0,
                                'generation': 'unknown',
                                'description': 'No metadata',
                                'architecture': 'unknown'
                            }
                    except:
                        metadata = {
                            'fitness': 0.0,
                            'generation': 'unknown',
                            'description': 'No metadata',
                            'architecture': 'unknown'
                        }
                
                models.append({
                    'filename': model_file,
                    'fitness': metadata.get('fitness', 0.0),
                    'generation': metadata.get('generation', 'unknown'),
                    'description': metadata.get('description', ''),
                    'architecture': metadata.get('architecture', 'unknown'),
                    'file_size': os.path.getsize(model_file),
                    'modified_time': os.path.getmtime(model_file)
                })
            except Exception as e:
                print(f"⚠️  Erro ao processar modelo {model_file}: {e}")
        
        # Ordena por fitness (decrescente)
        return sorted(models, key=lambda x: x['fitness'], reverse=True)
    
    def _cleanup_old_models(self):
        """Remove modelos antigos mantendo apenas os mais recentes"""
        try:
            models = self.list_saved_models()
            if len(models) <= self.max_saved_models:
                return
            
            print(f"🧹 Limpando modelos antigos (mantendo {self.max_saved_models} melhores)...")
            
            # Mantém os modelos com melhor fitness
            models_to_keep = models[:self.max_saved_models]
            models_to_delete = models[self.max_saved_models:]
            
            for model in models_to_delete:
                try:
                    os.remove(model['filename'])
                    # Remove também o arquivo de metadados
                    metadata_file = model['filename'].replace('.json', '_metadata.json').replace('.pkl', '_metadata.json')
                    if os.path.exists(metadata_file):
                        os.remove(metadata_file)
                    print(f"🗑️  Modelo antigo removido: {os.path.basename(model['filename'])}")
                except Exception as e:
                    print(f"⚠️  Erro ao remover modelo {model['filename']}: {e}")
                    
        except Exception as e:
            print(f"⚠️  Erro na limpeza de modelos: {e}")
    
    def print_model_info(self, neural_network):
        """Imprime informações sobre o modelo"""
        try:
            info = neural_network.get_info()
            print("\n" + "="*50)
            print("📊 INFORMAÇÕES DO MODELO")
            print("="*50)
            print(f"🏗️  Arquitetura: {info['architecture']}")
            print(f"🔢 Total de parâmetros: {info['total_parameters']}")
            print(f"🎯 Fitness: {info['fitness']:.2f}")
            print(f"📅 Data de criação: {info['creation_date']}")
            print(f"📈 Estatísticas dos pesos:")
            print(f"   📊 Média: {info['weight_stats']['mean']:.4f}")
            print(f"   📐 Desvio padrão: {info['weight_stats']['std']:.4f}")
            print(f"   📉 Mínimo: {info['weight_stats']['min']:.4f}")
            print(f"   📈 Máximo: {info['weight_stats']['max']:.4f}")
            print("="*50)
        except Exception as e:
            print(f"❌ Erro ao exibir informações do modelo: {e}")
    
    def get_model_count(self):
        """Retorna o número de modelos salvos"""
        models = self.list_saved_models()
        return len(models)
    
    def delete_all_models(self):
        """Remove todos os modelos salvos"""
        try:
            models = self.list_saved_models()
            if not models:
                print("📭 Nenhum modelo para remover.")
                return
            
            confirm = input(f"⚠️  Tem certeza que deseja remover TODOS os {len(models)} modelos? (s/N): ").strip().lower()
            if confirm != 's':
                print("✅ Operação cancelada.")
                return
            
            for model in models:
                try:
                    os.remove(model['filename'])
                    metadata_file = model['filename'].replace('.json', '_metadata.json').replace('.pkl', '_metadata.json')
                    if os.path.exists(metadata_file):
                        os.remove(metadata_file)
                    print(f"🗑️  Removido: {os.path.basename(model['filename'])}")
                except Exception as e:
                    print(f"⚠️  Erro ao remover {model['filename']}: {e}")
            
            print("✅ Todos os modelos foram removidos!")
            
        except Exception as e:
            print(f"❌ Erro ao remover modelos: {e}")


# Teste simples
if __name__ == "__main__":
    print("🧪 Teste do Gerenciador de Modelos...")
    manager = ModelManager()
    
    # Testa listagem
    models = manager.list_saved_models()
    print(f"📁 Modelos encontrados: {len(models)}")
    
    # Testa exportação se houver modelos
    if models:
        best_model = manager.load_best_model()
        if best_model:
            print("📤 Testando exportação...")
            manager.export_model(best_model, "all")