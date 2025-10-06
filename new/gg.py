import torch, time

# Check device
print("CUDA Available:", torch.cuda.is_available())
print("CUDA Version:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))

# Matrix multiplication benchmark
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Big random matrices (4000 x 4000)
size = 4000
a = torch.rand(size, size, device=device)
b = torch.rand(size, size, device=device)

# Warm-up (GPU lazy init)
_ = torch.mm(a, b)

# Time it
torch.cuda.synchronize()
start = time.time()
_ = torch.mm(a, b)
torch.cuda.synchronize()
end = time.time()

print(f"Time for 4000x4000 matrix multiply on {device}: {end - start:.4f} seconds")
