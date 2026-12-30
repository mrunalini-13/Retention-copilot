# Retention-copilot

Most of the Telecom companies often lose customers to churn. What if they knew which customers were likely to leave and could act to retain them first? Retention Copilot is built for this. It helps the retention team check an existing customer's churn risk and find relevant retention policies for that risk level.


## Architecture

![Retention Copilot architecture](docs/Architecture.png)


## What it is

A multi-agent assistant for telecom retention teams. Ask about a customer in plain language and it looks up their profile, predicts churn risk, checks retention policy, and drafts a case only after a human approves it.
Built with LangGraph, Amazon Bedrock (Nova Pro), Amazon Bedrock AgentCore and MCP.

## How it works

The application uses a Supervisor-based multi-agent architecture with three specialist agents:

1. **Risk Analyst:** Retrieves customer information and predicts churn risk using the Logistic Regression model deployed through AWS Lambda.
2. **Policy Expert:** Searches the Amazon Bedrock Knowledge Base to retrieve relevant retention policies.
3. **Action Drafter:** Prepares retention recommendations and handles case creation, subject to human approval.

The Supervisor understands the user's request and delegates the task to the appropriate specialist agent.

### Request Flow

1. The retention team enters a question through the Streamlit application.
2. The request is sent to the Amazon Bedrock AgentCore Runtime.
3. The LangGraph Supervisor determines which specialist agent should handle the request.
4. The selected agent invokes the required MCP tools exposed via AgentCore gateway.
5. Customer information, churn predictions and policy details are retrieved as needed.
6. The agent prepares a response or retention recommendation.
7. If case creation is requested, the workflow pauses for human approval.
8. Once approved, the workflow resumes and creates the case. If rejected, no case will be created

## Key Features

- **Customer Lookup:** Retrieve existing customer information using natural language.
- **Churn Prediction:** Identify customers at risk of leaving using machine learning.
- **Policy-based Recommendations:** Retrieve relevant retention offers from the Amazon Bedrockknowledge base.
- **Multi-Agent Orchestration:** Delegate tasks to specialized agents using LangGraph.
- **Human-in-the-Loop:** Require approval before creating retention cases.
- **Conversational Memory:** Maintain relevant conversation context using AgentCore Memory.
- **Guardrails:** Apply Amazon Bedrock Guardrails for responsible model interactions.
- **Conversation Management:** Start new conversations and switch between chat sessions.


## Machine Learning

The project includes two separate machine learning workflows.

### 1. Logistic Regression – Churn Prediction

The existing copilot uses a Logistic Regression model deployed through AWS Lambda.

The Risk Analyst invokes the prediction API through the `predict_churn` MCP tool to obtain the customer's churn probability and risk category.

### 2. XGBoost – SageMaker Model Lifecycle

A separate SageMaker workflow supports:

- XGBoost model training.
- Model evaluation.
- Model registration using SageMaker Model Registry.
- Deployment of approved model versions to a SageMaker endpoint.

This workflow is maintained separately from the existing Logistic Regression prediction integration.

## Retrieval-Augmented Generation (RAG)

The Policy Expert uses Amazon Bedrock Knowledge Bases to retrieve relevant information from retention policy documents.

The retrieval process:

1. Retention policy documents are stored in the S3.
2. Amazon Bedrock Knowledge Bases processes and indexes the documents using vecor index from S3 vector bucket.
3. When a policy-related question is received, the Policy Expert invokes the `search_policies` MCP tool.
4. Relevant policy information is retrieved.
5. The retrieved context is used to generate policy-grounded responses and recommendations.

This helps ensure that retention recommendations are based on the available company policies.

## Human-in-the-Loop

Case creation is protected by a human approval mechanism.

1. The Action Drafter prepares the case details.
2. The workflow pauses and requests human approval.
3. The Streamlit application displays the case details for review.
4. The user can approve or reject the request.
5. The LangGraph workflow resumes based on the decision.
6. The case is created only when approval is granted.

## Getting Started

### Prerequisites

- Python 3.11
- Git
- AWS CLI
- Configured AWS credentials with required IAM user or role permissions

### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/mrunalini-13/Retention-copilot.git
   ```

2. Navigate to the project directory:

   ```bash
   cd Retention-copilot
   ```

3. Create a virtual environment:

   ```bash
   python -m venv venv
   ```

4. Activate the virtual environment:

   **Windows:**
   ```bash
   venv\Scripts\activate
   ```

   **Linux/macOS:**
   ```bash
   source venv/bin/activate
   ```

5. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

### Configuration

Configure AWS credentials:

```bash
aws configure
```
Enter your AWS Access Key ID, Secret Access Key, default region (`eu-north-1`), and output format when prompted.

Set the environment variables:

**Windows PowerShell:**

```powershell
$env:AWS_REGION="your-region"
$env:AGENTCORE_RUNTIME_ARN="your-agentcore-runtime-arn"
$env:AGENTCORE_QUALIFIER="your-agentcore-qualifier"
```

**Linux/macOS:**

```bash
export AWS_REGION="eu-north-1"
export AGENTCORE_RUNTIME_ARN="your-agentcore-runtime-arn"
export AGENTCORE_QUALIFIER="STAGING"
```
Replace the runtime ARN with the ARN of the deployed AgentCore Runtime you are authorized to invoke.

Verify your AWS credentials:

```bash
aws sts get-caller-identity
```

For AWS IAM Identity Center (SSO), use:

```bash
aws configure sso
```

Login to AWS:

```bash
aws login
```

Ensure that the configured AWS identity has permission to invoke the deployed Amazon Bedrock AgentCore Runtime.

### Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application opens in your browser. Users can start conversations, retrieve customer information, check churn risk, search retention policies, and prepare retention cases with human approval.

**Note:** The Streamlit frontend connects to an already deployed Amazon Bedrock AgentCore Runtime. Running `app.py` starts the frontend only and does not deploy or start the backend. 

**Optional Observability:** **Optional Observability:** LangSmith tracing can be enabled for monitoring and debugging agent execution, tool calls, and workflow behavior. The LangSmith API key is securely managed through AWS Secrets Manager and should not be hardcoded into the application. The application can run without LangSmith tracing enabled. Amazon Bedrock AgentCore Observability can also be used to monitor runtime traces.

