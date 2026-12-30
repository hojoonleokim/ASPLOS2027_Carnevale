"""Train ResNet-20 on CIFAR-10 (100 epochs) and store the model in models/."""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from networks.cifar10 import CHECKPOINT, cifar10  # noqa: E402
from networks.resnet20 import ResNet20  # noqa: E402

EPOCHS, BATCH = 100, 128


def main():
    torch.manual_seed(123)
    net = ResNet20().cuda()
    train, test = (
        torch.utils.data.DataLoader(cifar10(part), BATCH, shuffle=part, num_workers=4, persistent_workers=True)
        for part in (True, False)
    )
    steps = EPOCHS * len(train)
    warmup = 0.3 * steps
    sgd = torch.optim.SGD(net.parameters(), lr=0.1, weight_decay=5e-4, momentum=0.9, nesterov=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        sgd, lambda t: t / warmup if t < warmup else (1 + math.cos(math.pi * (t - warmup) / (steps - warmup))) / 2
    )
    for epoch in range(EPOCHS):
        net.train()
        for x, y in train:
            loss = torch.nn.functional.cross_entropy(net(x.cuda()), y.cuda())
            sgd.zero_grad()
            loss.backward()
            sgd.step()
            schedule.step()
        if epoch % 10 == 9:
            net.eval()
            with torch.no_grad():
                correct = sum((net(x.cuda()).argmax(1) == y.cuda()).sum().item() for x, y in test)
            print(
                f"epoch {epoch + 1}: loss {loss.item():.4f}, test accuracy {correct / len(test.dataset):.4f}",
                flush=True,
            )
    CHECKPOINT.parent.mkdir(exist_ok=True)
    torch.save(net.state_dict(), CHECKPOINT)


if __name__ == "__main__":
    main()
