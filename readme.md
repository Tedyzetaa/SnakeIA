Snake AI - Intelligent Reinforcement Learning Agent
🐍 Descrição do Projeto

Uma implementação completa de inteligência artificial para o jogo Snake usando aprendizado por reforço (Reinforcement Learning). O agente utiliza algoritmos de DQN (Deep Q-Network) e Algoritmos Genéticos para aprender a jogar Snake de forma autônoma.
🎯 Objetivo

Desenvolver um agente de IA capaz de:

    Jogar Snake de forma competente

    Aprender através de tentativa e erro

    Maximizar a pontuação através de estratégias inteligentes

    Evitar colisões e otimizar movimentos

🏗️ Estrutura do Projeto
text

snake-ai/
├── 1.0/                          # Versão do projeto
├── exported_models/              # Modelos treinados exportados
├── saved_models/                 # Modelos salvos durante treinamento
├── src/                          # Código fonte principal
│   ├── agents/                   # Implementações dos agentes de IA
│   ├── environment/              # Ambiente do jogo
│   ├── models/                   # Redes neurais
│   ├── utils/                    # Utilitários
│   └── training/                 # Scripts de treinamento
├── main.py                       # Script principal
├── snake_game.py                 # Implementação do jogo Snake
├── genetic_algorithm.py          # Algoritmo genético
├── neural_network.py             # Redes neurais
├── visualization.py              # Visualização de resultados
├── dashboard_training.py         # Dashboard de treinamento
├── model_manager.py              # Gerenciador de modelos
├── config.py                     # Configurações do projeto
├── environment.yml               # Configuração do ambiente Conda
├── install_requirements.py       # Instalador de dependências
├── run_snake_ai.bat              # Script de execução Windows
├── check_environment.py          # Verificador de ambiente
├── quick_test.py                 # Testes rápidos
├── test_python.py                # Testes do Python
├── console.txt                   # Logs do console
├── index.html                    # Dashboard web
└── testejson                     # Testes com JSON

🚀 Tecnologias Utilizadas

    Python 3.8+

    PyTorch/TensorFlow - Redes neurais e aprendizado profundo

    NumPy - Computação numérica

    Matplotlib/Plotly - Visualização de resultados

    OpenCV/Pygame - Renderização do jogo

    Flask/Streamlit - Dashboard web (opcional)

⚙️ Instalação
Pré-requisitos

    Python 3.8 ou superior

    Miniconda/Anaconda (recomendado)

Configuração do Ambiente

    Navegue até o diretório do projeto:

bash

cd C:\snake\1.0

    Crie e ative o ambiente virtual:

bash

conda create -n snake-ai python=3.8
conda activate snake-ai

    Instale as dependências:

bash

python install_requirements.py

ou
bash

pip install -r environment.yml

    Verifique o ambiente:

bash

python check_environment.py

🎮 Como Usar
Execução Rápida
bash

# Usar o script batch (Windows)
run_snake_ai.bat

# Ou executar diretamente
python main.py

Treinamento do Agente
bash

# Treinamento com DQN
python main.py --mode train --algorithm dqn --episodes 1000

# Treinamento com Algoritmo Genético
python main.py --mode train --algorithm genetic --generations 100

# Treinamento com configuração customizada
python main.py --config config.py

Visualização e Testes
bash

# Dashboard de treinamento
python dashboard_training.py

# Teste rápido
python quick_test.py

# Visualização de resultados
python visualization.py

Desenvolvimento
bash

# Verificar ambiente Python
python test_python.py

# Testar JSON
python testejson

🔧 Arquivos Principais
Código Core

    main.py - Script principal com interface de linha de comando

    snake_game.py - Implementação completa do jogo Snake

    neural_network.py - Arquiteturas de redes neurais

    genetic_algorithm.py - Implementação de algoritmo genético

Gerenciamento

    model_manager.py - Salvar/carregar modelos treinados

    config.py - Configurações e hiperparâmetros

    visualization.py - Visualização de métricas e resultados

Utilitários

    dashboard_training.py - Dashboard para monitorar treinamento

    check_environment.py - Verificar dependências e ambiente

    install_requirements.py - Instalador automático de dependências

🎯 Funcionalidades
Agentes Implementados

    DQN (Deep Q-Network) - Aprendizado por reforço profundo

    Algoritmo Genético - Evolução de estratégias

    Híbrido - Combinação de ambas as abordagens

Características do Jogo

    Ambiente grid-based

    Sistema de recompensas configurável

    Múltiplos níveis de dificuldade

    Renderização visual opcional

Métricas Monitoradas

    Pontuação por episódio

    Taxa de sucesso

    Evolução do aprendizado

    Comparação entre algoritmos

📊 Resultados e Análise
Visualização de Dados
bash

# Gerar gráficos de performance
python visualization.py --mode plots

# Dashboard interativo
python dashboard_training.py --live

Exportação de Modelos

Os modelos treinados são automaticamente salvos em:

    saved_models/ - Durante o treinamento

    exported_models/ - Modelos finais exportados

🐛 Troubleshooting
Problemas Comuns

    Dependências faltando:

bash

python install_requirements.py
python check_environment.py

    Problemas com ambiente virtual:

bash

conda deactivate
conda activate snake-ai

    Erros de importação:

bash

python test_python.py

Comandos Úteis
bash

# Verificar se os arquivos estão acessíveis
dir /a

# Teste rápido do sistema
python quick_test.py

# Reiniciar Explorer se arquivos não aparecerem
explorer .

🤝 Contribuição

Para contribuir com o projeto:

    Teste o ambiente: python check_environment.py

    Execute os testes: python quick_test.py

    Faça mudanças e teste: python main.py --mode test

    Verifique a visualização: python visualization.py

📝 Licença

Este projeto está sob a licença MIT.
🙋‍♂️ Autor

Teddy
📚 Próximos Desenvolvimentos

    Implementar CNN para visão

    Adicionar multi-agente

    Interface web melhorada

    Análise comparativa de algoritmos

    Exportação para produção

🎮 Para executar o projeto rapidamente, use run_snake_ai.bat ou python main.py
