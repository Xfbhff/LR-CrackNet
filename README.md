# LR: Self-Derived Multi-Modal Knowledge Distillation for Real-time Road Crack Detection

## Training

* First, we proceed with the first phase of training for the teacher model:
    ```
    python train.py
    ```
* Next, we proceed to the second phase of training for the teacher model:
    ```
    python teacher.py
    ```
* Finally, we obtained the desired model through knowledge distillation and adversarial learning:
    ```
    python GAN.py
    ```
## Visualizing
 * You can run the following Python file to visualize the generated results:

    ```
    python save.py
    ```

## Notes

The datasets and final models are available at https://pan.baidu.com/s/1rHc9rFCQxsZXz599WChkgg?pwd=52eg