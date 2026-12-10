"""Estadística emparejada sin dependencias adicionales."""
import math
import random


def wilson(n,d,z=1.959963984540054):
    if not d:return {'n':n,'d':d,'estimate':None,'low':None,'high':None}
    p=n/d;den=1+z*z/d;mid=(p+z*z/(2*d))/den
    half=z*math.sqrt(p*(1-p)/d+z*z/(4*d*d))/den
    return {'n':n,'d':d,'estimate':p,'low':mid-half,'high':mid+half}


def mcnemar(a,b):
    if len(a)!=len(b):raise ValueError('Solo pares completos')
    improve=sum(not x and y for x,y in zip(a,b));worse=sum(x and not y for x,y in zip(a,b));d=improve+worse
    p=min(1.,2*sum(math.comb(d,k) for k in range(min(improve,worse)+1))/2**d) if d else 1.
    return {'n_pairs':len(a),'improved':improve,'worsened':worse,'p_two_sided_exact':p,
            'difference':(sum(b)-sum(a))/len(a) if a else None}


def paired_bootstrap(a,b,iterations=10000,seed=20261206):
    if len(a)!=len(b) or not a:raise ValueError('Pares completos no vacíos')
    differences=[y-x for x,y in zip(a,b)];rng=random.Random(seed)
    values=sorted(sum(rng.choice(differences) for _ in differences)/len(differences) for _ in range(iterations))
    return {'difference':sum(differences)/len(differences),'low':values[int(.025*iterations)],'high':values[min(iterations-1,int(.975*iterations))],'seed':seed,'iterations':iterations}


def holm(ps):
    order=sorted(range(len(ps)),key=lambda i:ps[i]);result=[0.]*len(ps);previous=0.
    for j,i in enumerate(order):previous=max(previous,min(1.,(len(ps)-j)*ps[i]));result[i]=previous
    return result


def power(n,improvement,worsening,alpha=.05):
    """Potencia exacta incondicional bajo probabilidades de pares discordantes."""
    discordance=improvement+worsening
    if not 0<=discordance<=1:raise ValueError('Probabilidades inválidas')
    if not discordance:return 0.
    probability=0.
    for d in range(1,n+1):
        pd=math.comb(n,d)*discordance**d*(1-discordance)**(n-d)
        for i in range(d+1):
            ptest=min(1.,2*sum(math.comb(d,k) for k in range(min(i,d-i)+1))/2**d)
            if ptest<=alpha:probability+=pd*math.comb(d,i)*(improvement/discordance)**i*(worsening/discordance)**(d-i)
    return probability
