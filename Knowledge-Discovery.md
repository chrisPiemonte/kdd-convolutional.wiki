
## 2 - Knowledge Discovery

Il Knowledge Discovery è un processo non banale di identificazione di pattern nei dati che siano validi, nuovi, potenzialmente utili e comprensibili. Per dati si intende un insieme di fatti, per pattern si intende un’espressione in un qualche linguaggio che descrive un sottoinsieme dei dati o un modello degli stessi. Estrarre un pattern quindi vuol dire trovare un modello dei dati o una descrizione di questi ad alto livello. Il termine processo è utilizzato perché il Knowledge Discovery richiede una serie di passi per essere attuato. I pattern estratti dovranno essere nuovi, validi con un certo grado di certezza, potenzialmente utili per i compiti per cui saranno usati e comprensibili per l’utente.

### 2.1 - Task

Il lavoro svolto si propone l’obiettivo di utilizzare le Reti Neurali per produrre regole di classificazione, con le quali diagnosticare la severità del Disturbo Respiratorio del Sonno attraverso rilevazioni effettuate su pazienti. Con questo proposito è stato applicato il processo di Knowledge Discovery ai dati forniti dal Dipartimento di Scienze Mediche e Chirurgiche dell'Università degli Studi di Foggia e su queste sono state effettuate diverse sperimentazioni utilizzando modelli di Reti Neurali Fully-Connected e Convolutional.

La funzione respiratoria è influenzata da molteplici sistemi di controllo, diretti a regolare i parametri respiratori in funzione delle diverse esigenze della vita vegetativa e di relazione. Particolare interesse è rappresentato dalla modalità di adattamento correlata al ritmo sonno-veglia. Durante la veglia la normale funzione respiratoria è assicurata dal controllo e dalla possibilità di intervento del sistema nervoso centrale e la pervietà delle vie aeree superiori è normalmente assicurata da un adeguato tono delle relative strutture muscolari. Per contro il sonno è una condizione fisiologica relativamente sfavorevole per la respirazione.

Quando le modificazioni della funzione proprie del sonno si sovrappongono ad una patologia respiratoria o ad una anomalia anatomica delle prime vie aeree, possono prodursi disturbi respiratori del sonno di diversa natura e gravità. Ai disturbi respiratori del sonno (**DRS**) viene oggi fornita sempre maggiore attenzione nell’ambito delle malattie dell’apparato respiratorio.

Le conseguenze dei disturbi respiratori del sonno vanno dai disturbi dell'umore al pericolo di vita, dovute al fatto che l'ossigenazione del sangue viene ad essere temporaneamente compromessa spesso in modo serio, e poiché il fenomeno può ripetersi decine di volte ogni notte, questo si traduce in uno stato di "stress" reiterato per gli organi più sensibili allo stato di ossigenazione ematica: cuore e cervello. Così per una malattia che origina dal sonno, presto le conseguenze diventano visibili e si palesano durante la veglia. E' infatti comune che la sindrome delle apnee ostruttive nel sonno, uno dei più comuni DRS, si accompagni ad ipertensione e aritmie. 

Inoltre i pazienti con questa sindrome hanno un rischio maggiore rispetto alla popolazione normale di avere episodi di infarto cardiaco o di ictus cerebrale. A causa della eccessiva sonnolenza diurna, che può arrivare a compromettere le normali occupazioni di vita sociale e lavorativa, i pazienti con il disturbo hanno inoltre un elevatissimo rischio di incorrere in incidenti automobilistici, infatti quasi il 20% di tutte le lesioni gravi da incidenti d’auto nella popolazione generale sono associati proprio alla sonnolenza di chi guida.

### 2.2 - Data Understanding

Il dataset in esame è composto da 313 campioni, ciascuno dei quali è composto da 21 feature, di individui affetti da disturbi respiratori del sonno con la relativa severità del disturbo diagnosticato. Molti attributi presentano una quantità notevole di valori mancanti. I dati ricevuti sono privi di qualunque informazione che permetta l'individuazione dei pazienti coinvolti nella raccolta dei dati.


| Feature                  | Missing values |
| -------------            |:--------------:|
| AHI                                  |  0 |
| aa                                   |  0 |
| sex                                  |  0 |
| BMI                                  | 17 |
| ESS                                  | 66 |
| SMOKE                                |  0 |
| Mallampati                           | 84 |
| Tipo di Russamento                   | 68 |
| Frequenza della stanchezza           | 60 |
| Frequenza dei risvegli               | 64 |
| Frequenza Apnee                      | 65 |
| Frequenza Addormentamento alla guida | 70 |
| IPERTENSIONE.                        |  0 |
| CARDIOPATIA                          |  0 |
| DIABETE                              |  0 |
| paO2                                 | 12 |
| paCO2                                | 12 |
| FVC%                                 | 35 |
| FEV1%                                | 35 |
| Tiff                                 | 35 |

In seguito viene riportata la distribuzione dei vari attributi.

<p align="center">

<img src="https://github.com/cmencar/srbd-anaconda/blob/master/doc/images/dist-curves.png?raw=true" width="800"> 

<img src="https://github.com/cmencar/srbd-anaconda/blob/master/doc/images/boxplot.png?raw=true" width="800">

<img src="https://github.com/cmencar/srbd-anaconda/blob/master/doc/images/hist.png?raw=true" width="800">

</p>

### 2.3 - Preprocessing

In questa fase del processo di Knowledge Discovery è necessario stimare la bontà dei dati a disposizione, in modo da fornire dati in formato idoneo per la fase successiva di training, tenendo sempre a mente gli obiettivi prefissati all'inizio del processo.

#### 2.3.1 - Missing Values
Per la presenza di un alto numero di dati mancanti e la bassa cardinalità di campioni nel dataset, sono state utilizzate tre diverse tecniche per la loro gestione, descritte in seguito.

##### Rimozione valori mancanti
Nel primo caso sono state semplicemente rimosse tutte le osservazioni contenenti valori mancanti, portando il numero di osservazioni da 313 a 168.

##### Sostituzione valori mancanti
Nel secondo caso sono stati sostituiti i valori mancanti negli attributi **BMI**, **ESS**, **paO2**, **paCO2**, **FVC%**, **FEV1%**, **Tiff**, con la media, mentre quelli negli attributi **Mallampati**, **Tipo di Russamento**, **Frequenza della stanchezza**, **Frequenza dei risvegli**, **Frequenza Apnee**, **Frequenza Addormentamento alla guida** sono stati sostituiti con la moda.

##### Predizione valori mancanti
Nell'ultimo caso i valori mancanti sono stati stimati, usando come predittori solo le feature che non hanno presentato valori mancanti, ovvero **Severita**, **AHI**, **aa**, **sex**, **SMOKE**, **IPERTENSIONE.**, **CARDIOPATIA**, **DIABETE**.

Anche in questo caso è stata fatta distinzione tra le feature discrete e quelle continue. Per le prime, i valori mancanti sono stati stimati attraverso un classificatore **Random Forest** con 10 alberi aventi profondità massima pari a 5. Per la stima dei valori continui, invece, sono stati utilizzati metodi di regressione **Support Vector Regression** usando un kernel **RBF** con **gamma** pari a 0.1 e **c** pari a 1e3

#### 2.3.2 - Normalizzazione
La normalizzazione è una fase necessaria in quanto le varie feature presentano differenti scale di grandezza. Inoltre portando i vettori ad avere norma unitaria, algoritmi basati sulla discesa del gradiente arrivano prima a convergenza, in quanto i passi da fare ad ogni iterazione verso il minimo saranno influenzati dalla scala di grandezza delle varie feature. L'ottimo locale potrebbe trovarsi a poca distanza lungo un asse ma lontano in un altro asse, questo porterebbe ad effettuare passi troppo piccoli, rapportati alla distanza sull'asse più vicino al minimo, ed a convergere più lentamente.

<p align="center">
<img src="https://qph.ec.quoracdn.net/main-qimg-1b083a97e971a02251fc4b2ff6f43dfc.webp" width="500"> 
</p>

#### 2.3.3 - Sampling
Il dataset è stato suddiviso in strati, uno per ogni valore dell'attributo target **Severita**, e da questi sono state prelevate osservazioni in numero tale da rendere uguale il numero di osservazioni in ogni strato. Questo ha comunque portato ad una riduzione significativa del dataset a 100 osservazioni, in quanto la classe meno ricorrente presenta 25 istanze.

### 2.4 - Training
Le reti neurali sono state addestrate utilizzando Python 3.5.4 e Tensorflow 1.3.0 come libreria, tutte le dipendenze sono specificate nel file [requirements.txt](https://github.com/cmencar/srbd-anaconda/blob/master/requirements.txt). Le configurazioni degli iperparametri con i quali sono stati ricavati i risultati saranno mostrati nella sezione succcessiva di [Evaluation](https://github.com/cmencar/srbd-anaconda/wiki/Knowledge-Discovery#25---evaluation). Di seguito saranno riportate le scelte effettuate per l'architettura delle reti fully-connected e convolutional, per la funzione costo e per l'algoritmo di ottimizzazione, comuni in tutte le configurazioni.

#### Cross Entropy
Come funzione costo è stato scelta la funzione Cross Entropy. Questa viene maggiormente utilizzata in problemi di classificazione rispetto alla MSE. L'obiettivo è quello di minimizzare il numero di esempi classificati incorrettamente attraverso l'aumento esponenziale dell errore all'allontanamento dell'output al valore desiderato, comportandosi meglio rispetto alla MSE per funzioni non lineari.

#### Ottimizzatore AdaGrad
AdaGrad (Adaptive Gradient algorithm) è una versione modificata dello Stochastic Gradient Descent che presenta un learning rate diverso per ogni parametro. Intuitivamente il learning rate viene aumentato per i parametri che risultano rari e diminuito per quelli meno rari. Questa strategia spesso migliora le performance, arrivando prima a convergenza quando i parametri più sparsi sono quelli più informativi. Rimane necessario inizializzare il valore del learning rate, ma questo poi viene adattato automaticamente ai singoli parametri.

#### Layer di Convolution
Data la natura monodimensionale degli esempi di input ed alla non rilevanza dell'ordine delle feature, è stato utilizzato un solo strato di convoluzione. Inoltre sono stati utilizzati solamente kernel di lunghezza 19 (lunghezza di tutto il vettore di input) o di lunghezza 1. Questa decisione è stata presa perchè i gli attributi, come detto, non presentano una dipendenza spaziale gli uni dagli altri.

### 2.5 - Evaluation
I valori degli iperparametri sono riportati nelle tabelle, dove per ogni configurazione è stato ricavato il valore di cross validation.

#### Cross Validation
La k-fold cross-validation consiste nella suddivisione del dataset totale in k parti di uguale numerosità e, ad ogni passo, la k-esima parte del dataset viene utilizzata come test set, mentre la restante parte costituisce il training set. Così, per ognuna delle k parti si allena il modello, evitando quindi problemi di overfitting, ma anche di campionamento asimmetrico del training dataset, tipico della suddivisione del dataset in due sole parti. In altre parole, si suddivide il campione osservato in gruppi di egual numerosità, si esclude iterativamente un gruppo alla volta e lo si cerca di predire con i gruppi non esclusi. Ciò al fine di verificare la bontà del modello di predizione utilizzato. In questo caso la divisione del dataset in 10 parti è avvenuta in modo stratificato, ovvero mantenendo costanti le proporzioni dei valori della classe target in tutti i fold.

##### CV-SCORE
* Il modello è addestrato utilizzando come training set **k-1** fold del dataset originale
* Le performance vengono misurate utilizzando l'unico fold rimanente per calcolare l'accuratezza del modello
* Si ripete il tutto **k** volte, utilizzando come test set ogni volta un fold diverso
* Ottenuti **k** valori di accuratezza, il CV-SCORE è ottenuto facendo la media di questi

Le metriche riportate in seguito sono relative al dataset con i valori mancanti sostituiti con la media o con la moda, il quale ha restituito valori complessivamente migliori, e con le feature normalizzate. La normalizzazione tuttavia non ha inciso significativamente sulle performance, fattore dovuto principalmente all'utilizzo di [AdaGrad](https://github.com/cmencar/srbd-anaconda/wiki/Knowledge-Discovery#ottimizzatore-adagrad) come algoritmo di discesa del gradiente. Il campionamento stratificato non è stato utilizzato in quanto diminuiva di molto le osservazioni già in numero ridotto, suggerendo un approccio al problema del bilanciamento dei dati diverso (SMOTE). 

#### Metriche Rete Dense 

| input  | hidden  | output  | learning rate | batch size | CV-SCORE |
| ------ | ------- | ------- | ------------- | ---------- |:--------:|
|   19   |   -     |   4     | 0.002 	     | 10         | 0.358233 |
|   19   |   -     |   4     | 0.002	     | 100        | 0.388014 |
|   19   |   -     |   4     | 0.002	     | 250        | 0.392992 |
|   19   |   -     |   4     | 0.003 	     | 10         | 0.359602 |
|   19   |   -     |   4     | 0.003	     | 100        | 0.377474 |
|   19   |   -     |   4     | 0.003	     | 250        | 0.389962 |
|   19   |   10    |   4     | 0.002 	     | 10         | 0.403434 |
|   19   |   10    |   4     | 0.002 	     | 100        | 0.391685 |
|   19   |   10    |   4     | 0.002 	     | 250        | 0.389383 |
|   19   |   10    |   4     | 0.003 	     | 10         | 0.360670 |
|   19   |   10    |   4     | 0.003 	     | 100        | 0.411738 |
|   19   |   10    |   4     | 0.003 	     | 250        | 0.407496 |
|   19   |   7     |   4     | 0.002         | 10         | 0.373822 |
|   19   |   7     |   4     | 0.002         | 100        | 0.391685 |
|   19   |   7     |   4     | 0.002 	     | 250        | 0.375758 |
|   19   |   7     |   4     | 0.003 	     | 10         | 0.377889 |
|   19   |   7     |   4     | 0.003 	     | 100        | 0.378532 |
|   19   |   7     |   4     | 0.003 	     | 250        | 0.399153 |
|   19   |   4     |   4     | 0.002 	     | 10         | 0.393285 |
|   19   |   4     |   4     | 0.002 	     | 100        | 0.381344 |
|   19   |   4     |   4     | 0.002 	     | 250        | 0.417503 |
|   19   |   4     |   4     | 0.003 	     | 10         | 0.414121 |
|   19   |   4     |   4     | 0.003 	     | 100        | 0.339783 |
|   19   |   4     |   4     | 0.003 	     | 250        | 0.387305 |

#### Metriche Rete Convolutional

| input  | hidden  | output  | kernel size | # of kernels | learning rate | batch size | CV-SCORE |
| ------ | ------- | ------- | ----------- | ------------ | ------------- | ---------- |:--------:|
|   19   |    -    |    4    |     19      |       1      |  0.002        | 10	       | 0.392510 |
|   19   |    -    |    4    |     19      |       1      |  0.002        | 100	       | 0.398892 |
|   19   |    -    |    4    |     19      |       1      |  0.002        | 250	       | 0.359583 |
|   19   |    -    |    4    |     19      |       1      |  0.003        | 10	       | 0.425758 |
|   19   |    -    |    4    |     19      |       1      |  0.003        | 100	       | 0.418889 |
|   19   |    -    |    4    |     19      |       1      |  0.003        | 250	       | 0.393757 |
|   19   |    -    |    4    |     19      |       3      |  0.002        | 10	       | 0.382701 |
|   19   |    -    |    4    |     19      |       3      |  0.002        | 100	       | 0.373830 |
|   19   |    -    |    4    |     19      |       3      |  0.002        | 250	       | 0.377777 |
|   19   |    -    |    4    |     19      |       3      |  0.003        | 10	       | 0.386726 |
|   19   |    -    |    4    |     19      |       3      |  0.003        | 100	       | 0.385651 |
|   19   |    -    |    4    |     19      |       3      |  0.003        | 250	       | 0.379414 |
|   19   |    -    |    4    |     1       |       1      |  0.002        | 10	       | 0.390052 |
|   19   |    -    |    4    |     1       |       1      |  0.002        | 100	       | 0.419314 |
|   19   |    -    |    4    |     1       |       1      |  0.002        | 250	       | 0.384627 |
|   19   |    -    |    4    |     1       |       1      |  0.003        | 10	       | 0.353845 |
|   19   |    -    |    4    |     1       |       1      |  0.003        | 100	       | 0.390787 |
|   19   |    -    |    4    |     1       |       1      |  0.003        | 250	       | 0.371332 |
|   19   |    -    |    4    |     1       |       3      |  0.002        | 10	       | 0.400795 |
|   19   |    -    |    4    |     1       |       3      |  0.002        | 100	       | 0.404001 |
|   19   |    -    |    4    |     1       |       3      |  0.002        | 250	       | 0.387097 |
|   19   |    -    |    4    |     1       |       3      |  0.003        | 10	       | 0.376941 |
|   19   |    -    |    4    |     1       |       3      |  0.003        | 100	       | 0.393925 |
|   19   |    -    |    4    |     1       |       3      |  0.003        | 250	       | 0.344179 |
|   19   |   10    |    4    |     19      |       1      |  0.002        |  10	       | 0.335917 |
|   19   |   10    |    4    |     19      |       1      |  0.002        |  100       | 0.390531 |
|   19   |   10    |    4    |     19      |       1      |  0.002        |  250       | 0.365299 |
|   19   |   10    |    4    |     19      |       1      |  0.003        |  10	       | 0.326312 |
|   19   |   10    |    4    |     19      |       1      |  0.003        |  100       | 0.403116 |
|   19   |   10    |    4    |     19      |       1      |  0.003        |  250       | 0.335135 |
|   19   |   10    |    4    |     19      |       3      |  0.002        |  10	       | 0.363266 |
|   19   |   10    |    4    |     19      |       3      |  0.002        |  100       | 0.376012 |
|   19   |   10    |    4    |     19      |       3      |  0.002        |  250       | 0.372095 |
|   19   |   10    |    4    |     19      |       3      |  0.003        |  10	       | 0.376223 |
|   19   |   10    |    4    |     19      |       3      |  0.003        |  100       | 0.345624 |
|   19   |   10    |    4    |     19      |       3      |  0.003        |  250       | 0.355506 |
|   19   |   10    |    4    |     1       |       1      |  0.002        |  10	       | 0.348512 |
|   19   |   10    |    4    |     1       |       1      |  0.002        |  100       | 0.364155 |
|   19   |   10    |    4    |     1       |       1      |  0.002        |  250       | 0.389568 |
|   19   |   10    |    4    |     1       |       1      |  0.003        |  10	       | 0.357784 |
|   19   |   10    |    4    |     1       |       1      |  0.003        |  100       | 0.354275 |
|   19   |   10    |    4    |     1       |       1      |  0.003        |  250       | 0.364439 |
|   19   |   10    |    4    |     1       |       3      |  0.002        |  10	       | 0.357547 |
|   19   |   10    |    4    |     1       |       3      |  0.002        |  100       | 0.339492 |
|   19   |   10    |    4    |     1       |       3      |  0.002        |  250       | 0.364294 |
|   19   |   10    |    4    |     1       |       3      |  0.003        |  10	       | 0.346856 |
|   19   |   10    |    4    |     1       |       3      |  0.003        |  100       | 0.350228 |
|   19   |   10    |    4    |     1       |       3      |  0.003        |  250       | 0.338084 |

