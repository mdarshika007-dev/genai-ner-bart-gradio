# Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned Transformer Model and Gradio Framework
## NAME : M.DARSHIKA
## REG NO : 212225220020

## AIM
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned Transformer model and deploying the application using the Gradio framework for user interaction and evaluation.

## PROBLEM STATEMENT
Identifying important information such as names of people, organizations, and locations from large amounts of unstructured text manually is time-consuming and inefficient. Therefore, an automated system is required to recognize and classify named entities from text using Natural Language Processing (NLP) techniques. This experiment aims to develop an interactive NER application using a fine-tuned BERT model through the Hugging Face API and deploy it using Gradio.

## DESIGN STEPS

### STEP 1: Import Libraries and Configure API
Import the required Python libraries such as Gradio, Requests, OS, and JSON. Load the Hugging Face API key and configure the API endpoint to access the pretrained NER model.

### STEP 2: Implement Named Entity Recognition
Define a function to send the input text to the Hugging Face Inference API. Process the returned response to identify and classify named entities such as persons, organizations, and locations. Merge subword tokens where necessary to obtain complete entity names.

### STEP 3: Develop and Deploy the Gradio Interface
Create an interactive Gradio interface using `gr.Interface()`. Configure a textbox to accept user input and a highlighted text component to display the recognized entities. Launch the application for user interaction and evaluation.

## PROGRAM

```
import gradio as gr

def extract_entities(text):
    results = ner(text)

    output = [] 
    for entity in results:
        output.append(
            f"{entity['word']} - {entity['entity_group']}"
        )

    return "\n".join(output)

demo = gr.Interface(
    fn=extract_entities,
    inputs=gr.Textbox(lines=4, label="Enter Text"),
    outputs=gr.Textbox(label="Extracted Entities"),
    title="Named Entity Recognition",
    description="NER using Transformers and Gradio"
)

demo.launch(share=False)

```

## OUTPUT

<img width="1445" height="898" alt="image" src="https://github.com/user-attachments/assets/9431b0f5-0ad3-4a9e-85b1-1c7fa79c181d" />

## RESULT

Thus, a prototype Named Entity Recognition application was developed successfully using the Hugging Face `dslim/bert-base-NER` model and Gradio framework. The application identifies and classifies named entities from user-provided text and presents the results through an interactive interface.
