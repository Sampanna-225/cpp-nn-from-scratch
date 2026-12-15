#include<iostream>
#include<vector>

using namespace std;

class Dense_Layer
{
private:
    vector<float> in , ou, w ,b;
    int in_size , hid_size , ou_size , in_row , in_col ;
public:
    Dense_Layer(const vector<float>& i ,  const vector<float>&o , int inn , int h , int ouu): in(move(i)), ou(move(o)), in_size(inn) ,hid_size(h) ,  ou_size(ouu) {}
    
    void show() const{
        for(const float& x : ou){
            cout << x << " ";
        }
        cout << "\n";
    }


    void forward() {
        
    }
    
};



int main(){

    return 0;
}