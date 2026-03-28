#!/usr/bin/env python3
"""tiny_nn - Tiny neural network from scratch (forward + backprop)."""
import sys, random, math

def sigmoid(x): return 1/(1+math.exp(-max(-500,min(500,x))))
def sigmoid_d(x): s=sigmoid(x); return s*(1-s)

class NeuralNet:
    def __init__(self, layers):
        self.weights=[]; self.biases=[]
        for i in range(len(layers)-1):
            w=[[random.gauss(0,0.5) for _ in range(layers[i])] for _ in range(layers[i+1])]
            b=[0.0]*layers[i+1]
            self.weights.append(w); self.biases.append(b)
    def forward(self, x):
        activations=[x]
        for w,b in zip(self.weights,self.biases):
            z=[sum(wi*xi for wi,xi in zip(wj,x))+bj for wj,bj in zip(w,b)]
            x=[sigmoid(zi) for zi in z]
            activations.append(x)
        return activations
    def train(self, X, Y, lr=0.5, epochs=1000):
        for epoch in range(epochs):
            total_loss=0
            for x,y in zip(X,Y):
                acts=self.forward(x)
                output=acts[-1]
                total_loss+=sum((o-t)**2 for o,t in zip(output,y))
                # Backprop (simplified for 2-layer)
                deltas=[[(o-t)*o*(1-o) for o,t in zip(output,y)]]
                for l in range(len(self.weights)-2,-1,-1):
                    d=[]
                    for j in range(len(acts[l+1])):
                        err=sum(self.weights[l+1][k][j]*deltas[0][k] for k in range(len(deltas[0])))
                        d.append(err*acts[l+1][j]*(1-acts[l+1][j]))
                    deltas.insert(0,d)
                for l in range(len(self.weights)):
                    for j in range(len(self.weights[l])):
                        for k in range(len(self.weights[l][j])):
                            self.weights[l][j][k]-=lr*deltas[l][j]*acts[l][k]
                        self.biases[l][j]-=lr*deltas[l][j]
            if epoch%(epochs//10)==0: print(f"  Epoch {epoch}: loss={total_loss:.4f}")

def xor_demo():
    nn=NeuralNet([2,4,1])
    X=[[0,0],[0,1],[1,0],[1,1]]; Y=[[0],[1],[1],[0]]
    nn.train(X,Y,lr=1.0,epochs=5000)
    print("\nXOR Results:")
    for x,y in zip(X,Y):
        pred=nn.forward(x)[-1][0]
        print(f"  {x} -> {pred:.4f} (expected {y[0]})")

def main():
    args=sys.argv[1:]
    if not args or args[0]=='xor': xor_demo()
    elif args[0]=='-h': print("Usage: tiny_nn.py xor")

if __name__=='__main__': main()
