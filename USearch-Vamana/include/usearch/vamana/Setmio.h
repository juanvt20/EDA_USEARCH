#ifndef SETMIO_H
#define SETMIO_H
#include <vector>
using namespace std;

template <class T> 
class Setmio{
    public:
    
    vector<T> datos; 
    Setmio(){
    }
    int size(){
        return datos.size();
    }
    bool empty(){
        return datos.empty();
    }
    void borrar_ultimo(){
        datos.pop_back();
    }
    bool count(const T& dato){
        for(const auto& i:datos){
            if(i==dato){
                return 1;
            }
        }
        return 0;
    }
    void insert(const T& dato){
        if(count(dato)) return;
        for(int i=0;i<datos.size();i++){
            if(dato<datos[i]) {
                datos.insert(datos.begin()+i,dato);
                return;
            }
        }
        datos.push_back(dato);
    }
    auto begin() {
        return datos.begin();
    }
    auto end() {
        return datos.end();
    }
    void erase(const T& dato) {
        for (int i = 0; i < datos.size(); i++) {
            if (datos[i] == dato) {
                datos.erase(datos.begin() + i);
                return; 
            }
        }
    }
};

#endif