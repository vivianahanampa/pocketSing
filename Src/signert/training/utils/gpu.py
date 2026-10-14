import torch


def list_gpus_available():
    if torch.cuda.is_available():
        cantidad_gpus = torch.cuda.device_count()
        print(f"Found {cantidad_gpus} GPUs available:")
        for i in range(cantidad_gpus):
            nombre_gpu = torch.cuda.get_device_name(i)
            print(f"GPU {i}: {nombre_gpu}")
    else:
        print("Not GPUs available")


if __name__ == "__main__":

    list_gpus_available()
