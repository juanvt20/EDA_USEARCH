#ifndef VAMANA_H
#define VAMANA_H

#include <vector>
#include <cmath>
#include "Setmio.h"
#include <cstdlib>
#include <algorithm>
#include <cstdint> 
#include <limits>
#include <cstddef>

namespace Vamana{
    struct Node{
        int i;
        vector <uint8_t> embeding;
        vector <int> vecinos;

        Node(int i,const vector <float>& embeding){
            this->i=i;
            this->embeding.reserve(embeding.size());
            for(float val : embeding){
                this->embeding.push_back(static_cast<uint8_t>(val));
            }
        }
        Node(int i, const uint8_t* fila, size_t dimensiones): i(i), embeding(fila, fila + dimensiones) {}//para la implementaciion usearch
    };
    class Vamana_index{
        public:
        vector<Node> G;
        uint32_t epoca = 0;  
        vector<uint32_t> procesado;

        int s=0;

        void funcion_vamana_index(float a,int L, int R);

        pair<vector<int>, Setmio<int>> greedy_search(int s, const vector<uint8_t>& x_q, int k, int tamL, bool bol=false, vector<pair<float, int>>* expandido=nullptr);

        void robust_prune(int p, Setmio<int>& V, float a, int R);

        void anadir(int id, const vector<float>& embeding);
        
        vector<int> buscar(const vector<float>& x_q, int k, int tamL);
        vector<int> buscar_op(const vector<float>& x_q, int k, int tamL);

        
        int nodo_inicial();
    };

    float dist_eucli(const vector <uint8_t>& A,const vector <uint8_t>& B);

    /*struct NNdescent{
        int NNid;
        float NNdistancia;
        Node NNmarcanueva;

        void NNvecinonuevo(Node& A);
        void NNreservaaleatoria(vector<Node> G);
    };*/
    
}

#endif 