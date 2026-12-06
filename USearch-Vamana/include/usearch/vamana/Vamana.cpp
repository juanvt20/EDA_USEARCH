#include "Vamana.h"
#include <iostream>
#include <limits>
#include <random>
#include <immintrin.h>
namespace Vamana {
/*float dist_eucli(const vector <uint8_t>& A,const vector <uint8_t>& B){
    float sum=0;
    for(int i =0;i<A.size();i++){
        sum=(A[i]-B[i])*(A[i]-B[i])+sum;
    }
    return sum;

}*/

float dist_eucli(const vector<uint8_t>& A, const vector<uint8_t>& B) {
    __m256i suma = _mm256_setzero_si256();
    
    for (int i = 0; i < A.size(); i += 16) {
        __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&A[i]));
        __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&B[i]));
        __m256i a16 = _mm256_cvtepu8_epi16(a);
        __m256i b16 = _mm256_cvtepu8_epi16(b);
        __m256i rest = _mm256_sub_epi16(a16, b16);
        __m256i cuadrados = _mm256_madd_epi16(rest, rest);
        suma = _mm256_add_epi32(suma, cuadrados);
    }

    int r[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r), suma);
    
    int total = 0;
    for (int mod=0;mod<8; mod++) {
        total += r[mod];
    }
    //el normal
    if (total > 16'777'216) {
        float sum=0;
        for(int i =0;i<A.size();i++){
            sum=(A[i]-B[i])*(A[i]-B[i])+sum;
        }
        return sum;
    }

    return static_cast<float>(total);
}
    
pair<vector<int>, Setmio<int>> Vamana_index::greedy_search(int s, const vector<uint8_t>& x_q, int k, int tamL, bool bol, vector<pair<float, int>>* expandido){
    
    
    //mejora 
    if(expandido){expandido->clear();}
    if(bol==true){
        if(procesado.size() != G.size()){                         
            procesado.assign(G.size(), 0);                        
        }                                                         
        if(epoca >= numeric_limits<uint32_t>::max() - 2){  
            fill(procesado.begin(), procesado.end(), 0);     
            epoca = 0;                                            
        }                                                         
        epoca += 2;                                               
    }


    //inicializar
    Setmio<pair<float, int>> L;
    //m
    if (bol) {
        L.datos.reserve(tamL);
    }//m

    float d=dist_eucli(G[s].embeding,x_q);

    //m
    if(bol){
        procesado[s] = epoca;  
    }//m
    L.insert({d,s});

    Setmio<int> V;

    //
    while(true){
        //encontrar p*
        int p=-1;
        float distancia_p=0;
        for(auto i:L){
            //m
            if(bol){
                if(procesado[i.second] == epoca){   
                    p=i.second;
                    distancia_p=i.first;
                    break;
                }
            }else{
            //m

                if(V.count(i.second)==0){
                    p=i.second;
                    distancia_p=i.first;
                    break;
                }
            }
        }
        if(p==-1){
            break;
        }

        if(expandido){
            expandido->push_back(make_pair(distancia_p,p));
        }
        //actualizar con vecinos el L
        for(int veci : G[p].vecinos){
            //m
            if(bol && procesado[veci] >= epoca){   
                continue;
            }//m
            float dveci = dist_eucli(G[veci].embeding, x_q);
            if (bol) {
                // Marcar la distancia calculada, aunque el candidato quede fuera
                procesado[veci] = epoca;  

                //m
                pair<float, int> candidato = {dveci, veci};

                if (L.size() == tamL) {
                    if (candidato >= L.datos.back()) {
                        continue;
                    }
                    L.datos.pop_back();
                }

                //m
                auto posicion = lower_bound(
                    L.datos.begin(), L.datos.end(), candidato
                );
                L.datos.insert(posicion, candidato);
            } else {
                L.insert({dveci, veci});
                
            }
        }
        if (bol) {
            procesado[p] = epoca + 1;   
        } else {
            V.insert(p);

            //m
            while (L.size() > tamL) {
                L.borrar_ultimo();
            }
        }
    }
    vector<int> L_id;
    for(auto i:L){
        if(L_id.size()>=k){
            break;
        }
        L_id.push_back(i.second);
    }
    return {L_id,V};

}

void Vamana_index::robust_prune(int p, Setmio<int>& V, float a, int R){
    // m
    vector<pair<float, int>> candidatos;
    
    for(auto veci:G[p].vecinos){
        candidatos.push_back({dist_eucli(G[p].embeding,G[veci].embeding), veci});
    }
    
    // m
    for(int i:V){
        if(i==p) continue; 
        bool ya_esta=false;
        for(auto c:candidatos){
            if(c.second==i){ ya_esta=true; break; }
        }
        if(!ya_esta){
            candidatos.push_back({dist_eucli(G[p].embeding,G[i].embeding), i});
        }
    }
    
    //m
    sort(candidatos.begin(), candidatos.end());
    
    G[p].vecinos.clear();
    a=a*a;
    vector<bool> descartado(candidatos.size(), false);

    for(int i=0; i<candidatos.size(); i++){
        if(descartado[i]) continue;

        //m
        int p_aster=candidatos[i].second;
        G[p].vecinos.push_back(p_aster);
        if(G[p].vecinos.size()>=R)break;

        for(int j=i+1; j<candidatos.size(); j++){
            if(descartado[j]) continue;
            if((a*dist_eucli(G[p_aster].embeding,G[candidatos[j].second].embeding))<=candidatos[j].first){
                descartado[j]=true;
            }
        }
    }

    //m
    vector<int> basura;
    for(int i:V){
        basura.push_back(i);
    }
    for(int i:basura){
        V.erase(i);
    }
}

void Vamana_index::funcion_vamana_index(float a,int L, int R){
    //cerr << "Ejecutando funcion_vamana_index() nativo para el alfa: " << a << endl;
    
    int semilla=2003;
    mt19937 generador(semilla);
    uniform_int_distribution<int> numaleatorio(0,G.size()-1);//en lugar del random por limite maximo no sirve para datasets gigantes
            
    for(int i=0;i<G.size();i++){
        Setmio<int> temp;
        while(temp.size()<R){
            int v = numaleatorio(generador);
            if(v != i){
                temp.insert(v);
            }
        }
        for(auto j:temp){
            G[i].vecinos.push_back(j);
        }
    }
    //cerr << "Vecinos iniciales listos\n";
    s=nodo_inicial();
    //cerr << "Ejecutando funcion_vamana_index() nativo para el alfa: " << a << endl;
    //cerr << "Punto de entrada listo\n";
    float tmpa=a;
    //a=1; //una pasada
    vector<pair<float, int>> expandidos;
    for(int pasada=1;pasada<2;pasada++){// una pasada = 1
        vector<int> o(G.size());
        for(int i = 0; i < G.size(); i++){
            o[i] = i;
        }
        shuffle(o.begin(),o.end(),generador);
        int procesados = 0;// para debug
        for(int i:o){
            auto L_V = greedy_search(s, G[i].embeding, 1, L,true, &expandidos);
            Setmio<int> V ;
            for(int nuevov=0;nuevov<expandidos.size();nuevov++){
                V.insert(expandidos[nuevov].second);
            }
            robust_prune(i, V, a, R);
            for(int j:G[i].vecinos){
                Setmio<int> V_j;
                for(int vec_j : G[j].vecinos){
                    V_j.insert(vec_j);
                }V_j.insert(i);

                if(V_j.size() > R){
                    robust_prune(j, V_j, a, R);
                } 
                
                else {
                    G[j].vecinos.clear();
                    for(int z : V_j){
                        G[j].vecinos.push_back(z);
                    }
                }

            }
            /*if (++procesados % 50000 == 0) {
                cerr << "Pasada " << (pasada + 1) << " | "<< procesados << "/" << G.size() << " nodos\n";
            }*/
        }
        
        a=tmpa;
    }

}

void Vamana_index::anadir(int id, const vector<float>& embedding) {
    //cerr << "Ejecutando añadir() nativo para el ID: " << id << endl;
    G.push_back(Node(id, embedding));
}

vector<int> Vamana_index::buscar(const vector<float>& x_q, int k, int tamL) {
    //cerr << "Ejecutando buscar() nativo para el s: " << s << endl;

    vector<uint8_t> x_q_b(x_q.size());
    for(size_t i = 0; i < x_q.size(); i++){
        x_q_b[i] = static_cast<uint8_t>(x_q[i]);
    }

    auto L_V = greedy_search(s, x_q_b, k, tamL);
    
    return L_V.first;
}

vector<int> Vamana_index::buscar_op(const vector<float>& x_q, int k, int tamL) {
    //cerr << "Ejecutando buscar() nativo para el s: " << s << endl;

    vector<uint8_t> x_q_b(x_q.size());
    for(size_t i = 0; i < x_q.size(); i++){
        x_q_b[i] = static_cast<uint8_t>(x_q[i]);
    }

    auto L_V = greedy_search(s, x_q_b, k, tamL,true);
    
    return L_V.first;
}

// mejora encontrar nodo inicial
int Vamana_index::nodo_inicial(){
    int N=G.size();
    int D=G[0].embeding.size();
    vector <float> centroide(D,0);
    
    for(int i=0;i<N;i++){
        for (int j=0;j<D;j++){
            centroide[j]=centroide[j]+G[i].embeding[j];
        }
    }

    for(int i=0;i<D;i++){
        centroide[i]=centroide[i]/N;
    }

    float cercano=numeric_limits<float>::infinity();
    int x=0;
    for(int i=0;i<N;i++){
        
        float dist = 0;
        for(int j = 0; j < D; j++){
            float diff = centroide[j] - static_cast<float>(G[i].embeding[j]);// en lugar de usar dist_eucli
            dist += (diff * diff);
        }

        if(cercano>dist){
            cercano=dist;
            x=i;
        }
    }
    return x;

}

}


